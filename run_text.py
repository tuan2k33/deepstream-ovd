#!/usr/bin/env python3
import configparser
import ctypes
import math
import os
import signal
import sys
import threading
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

import numpy as np
import torch
from pyservicemaker import Pipeline, BatchMetadataOperator, Probe, osd

import engines
import head as headmod
from text_encoder import PROMPT_FREE, PROMPT_FREE_LABEL, TextEncoder
from colors import object_color

CLASS_STRIDE = 16
GEN_MOD = 8
HIDDEN_MASK_THRESHOLD = 2.0
UNTRACKED = 0xFFFFFFFFFFFFFFFF
TRACKER_LIB = os.environ.get("DS_ROOT", "/opt/nvidia/deepstream/deepstream") + "/lib/libnvds_nvmultiobjecttracker.so"
CONFIG_PATH = Path(os.environ.get("DS_CONFIG", str(_HERE / "configs" / "text.txt")))
libc = ctypes.CDLL("libc.so.6")
libc.malloc.restype = ctypes.c_void_p
libc.malloc.argtypes = [ctypes.c_size_t]


def split_classes(prompt):
    return [c.strip() for c in prompt.split(",") if c.strip()]


def load_engine(folder):
    m = engines.load(folder)
    if m["classes"].get("mode") != "text":
        sys.exit(f"ERROR: {folder} has class mode {m['classes'].get('mode')!r}; this pipeline needs a text engine (ovd/2)")
    return m


def read_config():
    cfg = configparser.ConfigParser(inline_comment_prefixes=("#",))
    cfg.read(CONFIG_PATH)
    sources = [s.strip() for s in cfg.get("sources", "urls").strip().splitlines() if s.strip()]
    folder = cfg.get("model", "engine")
    folder = folder if os.path.isabs(folder) else os.path.normpath(os.path.join(CONFIG_PATH.resolve().parent, folder))
    prompts = {}
    for i in range(len(sources)):
        prompts[i] = split_classes(cfg.get(f"cam{i}", "prompt", fallback=""))
        if not prompts[i]:
            prompts[i] = [PROMPT_FREE]
    mcfg = dict(
        folder=folder,
        conf=cfg.getfloat("model", "conf", fallback=0.3),
        masks=cfg.getboolean("model", "masks", fallback=True),
        cuda_graph=cfg.getboolean("model", "cuda_graph", fallback=True),
        keep_text_encoder=cfg.getboolean("model", "keep_text_encoder", fallback=False),
    )
    pcfg = dict(
        width=cfg.getint("pipeline", "width", fallback=1280),
        height=cfg.getint("pipeline", "height", fallback=720),
        infer_interval=cfg.getint("pipeline", "infer_interval", fallback=5),
        run_seconds=cfg.getint("pipeline", "run_seconds", fallback=0),
        output_file=cfg.get("pipeline", "output_file", fallback=""),
    )
    return sources, mcfg, prompts, pcfg


def check_prompts(m, prompts):
    rows = sum(len(c) for c in prompts.values())
    if rows > m["head"]["max_rows"]:
        return f"{rows} classes over all cameras > head max_rows {m['head']['max_rows']}"
    for cam, c in prompts.items():
        if len(c) > CLASS_STRIDE:
            return f"cam{cam} has {len(c)} classes > {CLASS_STRIDE}"
    return None


def tracker_available():
    if not os.path.exists(TRACKER_LIB):
        return False
    try:
        ctypes.CDLL(TRACKER_LIB)
        return True
    except OSError:
        return False


class State:
    def __init__(self):
        self.lock = threading.Lock()
        self.gen = 0
        self.prompts = {}
        self.feats = {}
        self.gen_prompts = {}

    def set(self, prompts, feats):
        with self.lock:
            self.gen += 1
            self.prompts = dict(prompts)
            self.feats = feats
            self.gen_prompts[self.gen % GEN_MOD] = dict(prompts)
            return self.gen

    def snapshot(self):
        with self.lock:
            return self.gen, self.prompts, self.feats, dict(self.gen_prompts)


def build_feats(encoder, prompts):
    names = list(dict.fromkeys(c for cam in sorted(prompts) for c in prompts[cam]))
    f, mk = encoder.encode(names)
    idx = {n: i for i, n in enumerate(names)}
    return {cam: (f[[idx[c] for c in cl]], mk[[idx[c] for c in cl]]) for cam, cl in prompts.items()}


class Stats:
    KEYS = ("meta", "stage", "enqueue", "sync", "decode", "attach", "total")

    def __init__(self):
        self.lock = threading.Lock()
        self.reset()

    def reset(self):
        self.t = {k: 0.0 for k in self.KEYS}
        self.n = 0
        self.frames = 0
        self.rows = 0
        self.dets = 0

    def add(self, d, frames, rows, dets):
        with self.lock:
            for k in self.KEYS:
                self.t[k] += d.get(k, 0.0)
            self.n += 1
            self.frames += frames
            self.rows += rows
            self.dets += dets

    def report(self, tag):
        with self.lock:
            if not self.n:
                return
            avg = " ".join(f"{k}={self.t[k] / self.n * 1000:.2f}" for k in self.KEYS)
            print(f"[probe {tag}] batches={self.n} frames/b={self.frames / self.n:.2f} rows/b={self.rows / self.n:.2f} dets/b={self.dets / self.n:.2f} ms: {avg}", flush=True)
            self.reset()


class HeadProbe(BatchMetadataOperator):
    def __init__(self, head, state, conf, masks, width, height, net_wh, stats):
        super().__init__()
        self.head, self.state, self.conf, self.masks = head, state, conf, masks
        self.nw, self.nh = net_wh
        self.sx, self.sy = width / self.nw, height / self.nh
        self.stats = stats
        self.fpn_names = list(head.names[0].keys())
        self.cls_names = head.names[1]

    def handle_metadata(self, batch_meta):
        try:
            self._handle(batch_meta)
        except BaseException:
            import traceback
            traceback.print_exc()
            sys.stdout.flush()

    def _handle(self, batch_meta):
        pc = time.perf_counter
        T = {}
        t0 = pc()
        gen, prompts, feats, _ = self.state.snapshot()
        items = []
        for pos, fm in enumerate(batch_meta.frame_items):
            cam = fm.pad_index
            for um in fm.tensor_items:
                items.append((pos, cam, um.as_tensor_output().get_layers()))
                break
        if not items:
            return
        T["meta"] = pc() - t0
        t1 = pc()
        hd = self.head
        st = hd.stage
        rowmap = []
        r = 0
        with torch.cuda.stream(hd.stream):
            for fi, (pos, cam, layers) in enumerate(items):
                f, mk = feats[cam]
                k = f.shape[0]
                if r + k > hd.max_rows:
                    break
                for key, src_name in hd.names[0].items():
                    src = torch.from_dlpack(layers[src_name])
                    st[key][r:r + k].copy_(src.unsqueeze(0).expand(k, *src.shape))
                st[self.cls_names["features"]][r:r + k].copy_(f)
                st[self.cls_names["mask"]][r:r + k].copy_(mk)
                rowmap.extend((fi, s) for s in range(k))
                r += k
        T["stage"] = pc() - t1
        t2 = pc()
        with torch.cuda.stream(hd.stream):
            hd.enqueue(r)
        T["enqueue"] = pc() - t2
        t3 = pc()
        det, msk = hd.det_buf[:r], hd.msk_buf[:r]
        with torch.cuda.stream(hd.stream):
            sel = (det[..., 4] >= self.conf).nonzero()
            sel_cpu = sel.cpu()
            if sel_cpu.shape[0]:
                d = det[sel[:, 0], sel[:, 1]].float().cpu().numpy()
                m = msk[sel[:, 0], sel[:, 1]].float().cpu().numpy() if self.masks else None
            else:
                d, m = np.zeros((0, 6), np.float32), None
        hd.stream.synchronize()
        T["sync"] = pc() - t3
        t4 = pc()
        rr = sel_cpu[:, 0].numpy()
        results = []
        for row in np.unique(rr):
            ix = np.nonzero(rr == row)[0]
            keep = headmod.nms_xyxy(d[ix, :4], d[ix, 4])
            fi, slot = rowmap[row]
            for j in keep:
                results.append((fi, slot, d[ix[j]], None if m is None else m[ix[j]]))
        T["decode"] = pc() - t4
        t5 = pc()
        tag = gen % GEN_MOD * CLASS_STRIDE
        by_pos = {}
        for fi, slot, dd, mm in results:
            by_pos.setdefault(items[fi][0], []).append((slot, dd, mm))
        for pos, fm in enumerate(batch_meta.frame_items):
          for slot, dd, mm in by_pos.get(pos, []):
            obj = batch_meta.acquire_object_meta()
            obj.class_id = tag + slot
            obj.confidence = float(dd[4])
            obj.object_id = UNTRACKED
            obj.unique_component_id = 1
            x1, y1, x2, y2 = float(dd[0]), float(dd[1]), float(dd[2]), float(dd[3])
            rp = obj.rect_params
            rp.left, rp.top = x1 * self.sx, y1 * self.sy
            rp.width, rp.height = (x2 - x1) * self.sx, (y2 - y1) * self.sy
            rp.border_width = 3
            rp.has_bg_color = 0
            rp.border_color = osd.Color(1.0, 0.0, 0.0, 1.0)
            tp = obj.text_params
            tp.display_text = ""
            tp.x_offset = int(rp.left)
            tp.y_offset = max(0, int(rp.top) - 10)
            tp.font_params.name = osd.FontFamily.Serif
            tp.font_params.size = 11
            tp.font_params.color = osd.Color(1.0, 1.0, 1.0, 1.0)
            tp.set_bg_clr = 1
            tp.text_bg_clr = osd.Color(0.0, 0.0, 0.0, 1.0)
            if mm is not None:
                gx, gy = mm.shape[1] / self.nw, mm.shape[0] / self.nh
                cm = headmod.box_mask(mm, x1 * gx, y1 * gy, (x2 - x1) * gx, (y2 - y1) * gy)
                n = cm.size
                ptr = libc.malloc(n * 4)
                buf = np.ctypeslib.as_array((ctypes.c_float * n).from_address(ptr)).reshape(cm.shape)
                buf[...] = cm
                obj.mask_params.mask_array = buf
                obj.mask_params.threshold = 0.5
            fm.append(obj)
        T["attach"] = pc() - t5
        T["total"] = pc() - t0
        self.stats.add(T, len(items), r, len(results))


class PromptLabeler(BatchMetadataOperator):
    def __init__(self, state, stats_by_cam):
        super().__init__()
        self.state = state
        self.last_conf = {}
        self.cam_log = stats_by_cam

    def handle_metadata(self, batch_meta):
        now = time.time()
        gen, prompts, _, gen_prompts = self.state.snapshot()
        for fm in batch_meta.frame_items:
            cam = fm.pad_index
            classes = prompts.get(cam, [])
            prev = self.last_conf.get(cam, {})
            cur = {}
            shown_names = set()
            tags = set()
            nframe = 0
            for obj in fm.object_items:
                cid = int(obj.class_id)
                g = cid // CLASS_STRIDE % GEN_MOD
                slot = cid % CLASS_STRIDE
                gp = gen_prompts.get(g, {}).get(cam, [])
                name = gp[slot] if slot < len(gp) else "?"
                if name not in classes:
                    obj.rect_params.border_width = 0
                    obj.rect_params.has_bg_color = 0
                    obj.text_params.display_text = ""
                    obj.text_params.set_bg_clr = 0
                    obj.mask_params.threshold = HIDDEN_MASK_THRESHOLD
                    continue
                conf = float(obj.confidence)
                shown = conf if conf > 0.05 else prev.get(obj.object_id)
                cur[obj.object_id] = shown
                label = name or PROMPT_FREE_LABEL
                obj.rect_params.border_color = object_color(label, int(obj.object_id))
                obj.text_params.display_text = f"{label} {shown:.2f}" if shown else label
                shown_names.add(label)
                tags.add(g)
                nframe += 1
            self.last_conf[cam] = cur
            self.cam_log.append((now, cam, fm.frame_number, tuple(sorted(shown_names)), tuple(sorted(tags))))


def build_pipeline(sources, width, height, interval_cfg, infer_config, probes, output_file):
    p = Pipeline("ovd-text")
    names = [f"cam{i}" for i in range(len(sources))]
    for uri, name in zip(sources, names):
        p.add("nvurisrcbin", name, {"uri": uri, "latency": 500, "drop-on-latency": True})
    mux_props = {"batch-size": len(sources), "width": width, "height": height,
                 "live-source": not all(s.startswith("file:") for s in sources), "batched-push-timeout": 40000, "compute-hw": 1}
    if os.environ.get("DS_NVBUF_MEMTYPE"):
        mux_props["nvbuf-memory-type"] = int(os.environ["DS_NVBUF_MEMTYPE"])
    p.add("nvstreammux", "mux", mux_props)
    for name in names:
        p.link((name, "mux"), ("vsrc_%u", ""))
    use_tracker = tracker_available()
    p.add("nvinfer", "infer", {"config-file-path": infer_config, "interval": interval_cfg if use_tracker else 0, "output-tensor-meta": True})
    p.link("mux", "infer")
    p.attach("infer", Probe("head_probe", probes[0]))
    last = "infer"
    if use_tracker:
        p.add("nvtracker", "tracker", {"ll-lib-file": TRACKER_LIB, "ll-config-file": str(_HERE / "configs" / "tracker.yml"),
                                       "tracker-width": 640, "tracker-height": 384, "gpu-id": 0})
        p.link("infer", "tracker")
        last = "tracker"
    p.attach(last, Probe("prompt_labeler", probes[1]))
    n = len(sources)
    cols = math.ceil(math.sqrt(n))
    p.add("nvmultistreamtiler", "tiler", {"rows": math.ceil(n / cols), "columns": cols, "width": width, "height": height})
    p.link(last, "tiler")
    p.add("nvvideoconvert", "conv1", {})
    p.link("tiler", "conv1")
    p.add("nvdsosd", "osd", {"process-mode": 1, "display-text": True, "display-mask": True})
    p.link("conv1", "osd")
    p.add("nvvideoconvert", "conv2", {})
    p.link("osd", "conv2")
    p.add("capsfilter", "caps_sys", {"caps": "video/x-raw(memory:NVMM),format=NV12"})
    p.link("conv2", "caps_sys")
    p.add("nvv4l2h264enc", "enc", {"bitrate": 8000000, "iframeinterval": 25, "idrinterval": 25})
    p.link("caps_sys", "enc")
    p.add("h264parse", "parse", {})
    p.link("enc", "parse")
    p.add("mp4mux", "mp4mux", {})
    p.link("parse", "mp4mux")
    p.add("filesink", "sink", {"location": output_file, "sync": False, "async": False})
    p.link("mp4mux", "sink")
    return p


def watcher_thread(m, encoder, state, stop_event):
    last_mtime = CONFIG_PATH.stat().st_mtime
    while not stop_event.is_set():
        time.sleep(0.25)
        try:
            mtime = CONFIG_PATH.stat().st_mtime
        except FileNotFoundError:
            continue
        if mtime == last_mtime:
            continue
        last_mtime = mtime
        t0 = time.time()
        try:
            prompts = read_config()[2]
            if prompts == state.snapshot()[1]:
                continue
            bad = check_prompts(m, prompts)
            if bad:
                print(f"[watcher] ERROR: {bad}; keeping the current classes", flush=True)
                continue
            print(f"[watcher] t={t0:.3f} config change (mtime lag {t0 - mtime:.3f}s) prompts={prompts}", flush=True)
            feats = build_feats(encoder, prompts)
            torch.cuda.current_stream().synchronize()
            gen = state.set(prompts, feats)
            print(f"[watcher] t={time.time():.3f} generation {gen} applied, encode {time.time() - t0:.3f}s", flush=True)
        except BaseException as e:
            print(f"[watcher] error: {e!r}", flush=True)


def main():
    sources, mcfg, prompts, pcfg = read_config()
    m = load_engine(mcfg["folder"])
    if len(sources) > m["backbone"]["max_batch"]:
        sys.exit(f"ERROR: {len(sources)} cameras > backbone max_batch {m['backbone']['max_batch']}")
    bad = check_prompts(m, prompts)
    if bad:
        sys.exit(f"ERROR: {bad}")
    S = engines.input_wh(m["input"])
    print(f"[text] {len(sources)} cams prompts={prompts} masks={mcfg['masks']} cuda_graph={mcfg['cuda_graph']} keep_text_encoder={mcfg['keep_text_encoder']}", flush=True)

    encoder = TextEncoder(m, keep=mcfg["keep_text_encoder"])
    t0 = time.time()
    state = State()
    state.set(prompts, build_feats(encoder, prompts))
    print(f"[text] initial encode {time.time() - t0:.2f}s", flush=True)
    head = headmod.Head(m, use_graph=mcfg["cuda_graph"])
    stats = Stats()
    cam_log = []
    infer_config = engines.write_backbone_config(m, len(sources))

    default_out = f"output/text_{time.strftime('%Y%m%d_%H%M%S')}.mp4"
    output_file = str(_HERE / (pcfg["output_file"] or default_out))
    os.makedirs(os.path.dirname(output_file), exist_ok=True)

    hp = HeadProbe(head, state, mcfg["conf"], mcfg["masks"], pcfg["width"], pcfg["height"], S, stats)
    lbl = PromptLabeler(state, cam_log)
    pipeline = build_pipeline(sources, pcfg["width"], pcfg["height"], pcfg["infer_interval"], infer_config, (hp, lbl), output_file)

    pipeline_done = threading.Event()
    stop_called = threading.Event()
    stop_watcher = threading.Event()

    def _run():
        pipeline.start().wait()
        pipeline_done.set()

    def _shutdown(sig=None, frame=None):
        if not stop_called.is_set():
            stop_called.set()
            stop_watcher.set()
            time.sleep(3)
            pipeline.stop()

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)
    run_seconds = pcfg["run_seconds"]
    print(f"[text] interval={pcfg['infer_interval']} run={run_seconds}s -> {output_file}", flush=True)

    threading.Thread(target=_run, daemon=True).start()
    threading.Thread(target=watcher_thread, daemon=True, args=(m, encoder, state, stop_watcher)).start()
    t_start = time.time()
    print(f"[text] pipeline start t={t_start:.3f}", flush=True)

    def _timer():
        for elapsed in range(1, (run_seconds or 10**9) + 1):
            if pipeline_done.is_set() or stop_called.is_set():
                return
            time.sleep(1)
            if elapsed % 10 == 0:
                stats.report(f"{elapsed}s")
                print(f"[text] {elapsed}/{run_seconds}s frames={len(cam_log)}", flush=True)
        _shutdown()

    threading.Thread(target=_timer, daemon=True).start()
    pipeline_done.wait()
    t_end = time.time()
    stats.report("tail")

    log = list(cam_log)
    out = Path(output_file).with_suffix(".labels.tsv")
    with open(out, "w") as f:
        for t, cam, fn, names, tags in log:
            f.write(f"{t:.3f}\t{cam}\t{fn}\t{','.join(names)}\t{','.join(map(str, tags))}\n")
    if log:
        span = log[-1][0] - log[0][0]
        print(f"[text] output frames={len(log)} first->last {span:.1f}s -> {len(log) / span:.2f} fps total ({len(log) / span / len(sources):.2f} per camera)", flush=True)
        for cam in range(len(sources)):
            ts = [t for t, c, *_ in log if c == cam]
            gaps = np.diff(ts) if len(ts) > 1 else [0]
            print(f"[text] cam{cam}: {len(ts)} frames, max gap {max(gaps):.2f}s", flush=True)
    print(f"[text] Done -> {output_file} ({time.time() - t_start:.1f}s)", flush=True)
    recovered = output_file.replace(".mp4", "_fixed.mp4")
    ret = os.system(f"ffmpeg -y -fflags +discardcorrupt+igndts -i {output_file} -c:v libx264 -preset fast -crf 23 -movflags +faststart {recovered} 2>/dev/null")
    if ret == 0 and os.path.exists(recovered):
        os.replace(recovered, output_file)


if __name__ == "__main__":
    main()
