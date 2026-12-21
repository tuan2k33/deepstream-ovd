#!/usr/bin/env python3
import colorsys
import configparser
import math
import os
import signal
import sys
import threading
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from pyservicemaker import Pipeline, BatchMetadataOperator, Probe, osd

import engines

HIDDEN_MASK_THRESHOLD = 2.0
UNTRACKED = 0xFFFFFFFFFFFFFFFF

TRACKER_LIB = os.environ.get("DS_ROOT", "/opt/nvidia/deepstream/deepstream") + "/lib/libnvds_nvmultiobjecttracker.so"
CONFIG_PATH = Path(os.environ.get("DS_CONFIG", str(_HERE / "configs" / "baked.txt")))


def track_color(object_id, cls):
    key = cls if object_id == UNTRACKED else object_id
    r, g, b = colorsys.hsv_to_rgb((key * 0.618033988749895) % 1.0, 0.75, 1.0)
    return osd.Color(r, g, b, 1.0)


def tracker_available():
    import ctypes
    if not os.path.exists(TRACKER_LIB):
        return False
    try:
        ctypes.CDLL(TRACKER_LIB)
        return True
    except OSError:
        return False


def resolve(path):
    return path if os.path.isabs(path) else os.path.normpath(os.path.join(CONFIG_PATH.resolve().parent, path))


def read_config():
    cfg = configparser.ConfigParser(inline_comment_prefixes=("#",))
    cfg.read(CONFIG_PATH)
    sources = [s.strip() for s in cfg.get("sources", "urls").strip().splitlines() if s.strip()]
    model = dict(engines=resolve(cfg.get("model", "engines")), model=cfg.get("model", "model", fallback="").strip() or None,
                 size=cfg.getint("model", "size", fallback=0) or None)
    conf = cfg.getfloat("model", "conf", fallback=0.4)
    default_classes = [c.strip() for c in cfg.get("model", "classes", fallback="object").split(",") if c.strip()]

    camera_prompts = {}
    for i in range(len(sources)):
        sec = f"cam{i}"
        if cfg.has_section(sec) and cfg.get(sec, "classes", fallback=""):
            camera_prompts[i] = [c.strip() for c in cfg.get(sec, "classes").split(",") if c.strip()]
        else:
            camera_prompts[i] = default_classes

    pcfg = dict(
        width=cfg.getint("pipeline", "width", fallback=1920),
        height=cfg.getint("pipeline", "height", fallback=1080),
        infer_interval=cfg.getint("pipeline", "infer_interval", fallback=5),
        run_seconds=cfg.getint("pipeline", "run_seconds", fallback=0),
        output_file=cfg.get("pipeline", "output_file", fallback=""),
    )
    return sources, model, conf, camera_prompts, pcfg


def pick_engine(model, camera_prompts, size=None):
    union = engines.camera_union(camera_prompts)
    m = engines.pick_baked(model["engines"], union, size or model["size"], model["model"])
    if m is None:
        return None, None, union
    return m, engines.class_ids(m["classes"]["labels"], camera_prompts), union


class PerCameraFilter(BatchMetadataOperator):
    def __init__(self, union_classes, cam_to_cls_ids):
        super().__init__()
        self.lock = threading.Lock()
        self.union = union_classes
        self.allow = cam_to_cls_ids
        self.last_conf = {}

    def update(self, union_classes, cam_to_cls_ids):
        with self.lock:
            self.union = union_classes
            self.allow = cam_to_cls_ids

    def handle_metadata(self, batch_meta):
        with self.lock:
            union, allow = self.union, self.allow
        for frame_meta in batch_meta.frame_items:
            cam = frame_meta.pad_index
            allowed = set(allow.get(cam, []))
            cls_conf = {}
            prev = self.last_conf.get(cam, {})
            cur = {}
            for obj in frame_meta.object_items:
                cls = int(obj.class_id)
                name = union[cls] if cls < len(union) else str(cls)
                if cls in allowed:
                    conf = float(obj.confidence)
                    shown = conf if conf > 0.05 else prev.get(obj.object_id)
                    cur[obj.object_id] = shown
                    obj.rect_params.border_color = track_color(int(obj.object_id), cls)
                    obj.text_params.display_text = f"{name} {shown:.2f}" if shown else name
                    cls_conf.setdefault(name, []).append(conf)
                else:
                    obj.rect_params.border_width = 0
                    obj.rect_params.has_bg_color = 0
                    obj.text_params.display_text = ""
                    obj.text_params.set_bg_clr = 0
                    obj.mask_params.threshold = HIDDEN_MASK_THRESHOLD
            self.last_conf[cam] = cur
            if cls_conf:
                parts = [f"{n}×{len(cs)} avg={sum(cs)/len(cs):.2f} max={max(cs):.2f}"
                         for n, cs in cls_conf.items()]
                print(f"  cam{cam} #{frame_meta.frame_number}: {' | '.join(parts)}", flush=True)


def build_pipeline(sources, width, height, infer_interval, infer_config, flt, output_file):
    p = Pipeline("ovd-baked")
    names = [f"cam{i}" for i in range(len(sources))]

    for uri, name in zip(sources, names):
        p.add("nvurisrcbin", name, {"uri": uri, "latency": 500, "drop-on-latency": True})

    mux_props = {
        "batch-size":           len(sources),
        "width":                width,
        "height":               height,
        "live-source":          not all(s.startswith("file:") for s in sources),
        "batched-push-timeout": 40000,
        "compute-hw":           1,
    }
    if os.environ.get("DS_NVBUF_MEMTYPE"):
        mux_props["nvbuf-memory-type"] = int(os.environ["DS_NVBUF_MEMTYPE"])
    p.add("nvstreammux", "mux", mux_props)
    for name in names:
        p.link((name, "mux"), ("vsrc_%u", ""))

    interval = infer_interval if tracker_available() else 0
    p.add("nvinfer", "infer", {"config-file-path": infer_config, "interval": interval})
    p.link("mux", "infer")

    last = "infer"
    if tracker_available():
        p.add("nvtracker", "tracker", {
            "ll-lib-file":    TRACKER_LIB,
            "ll-config-file": str(_HERE / "configs" / "tracker.yml"),
            "tracker-width":  640,
            "tracker-height": 384,
            "gpu-id":         0,
        })
        p.link("infer", "tracker")
        last = "tracker"
    else:
        print("[ds9] WARNING: nvtracker not usable (missing libmosquitto.so.1 -> "
              "`sudo apt install -y libmosquitto1`). Running without a tracker, interval=0.")
    p.attach(last, Probe("percam_filter", flt))

    n = len(sources)
    cols = math.ceil(math.sqrt(n))
    rows = math.ceil(n / cols)
    p.add("nvmultistreamtiler", "tiler", {"rows": rows, "columns": cols, "width": width, "height": height})
    p.link(last, "tiler")

    p.add("nvvideoconvert", "conv1", {})
    p.link("tiler", "conv1")

    p.add("nvdsosd", "osd", {"process-mode": 1, "display-text": True, "display-mask": True})
    p.link("conv1", "osd")

    p.add("nvvideoconvert", "conv2", {})
    p.link("osd", "conv2")
    p.add("capsfilter", "caps_sys", {"caps": "video/x-raw(memory:NVMM),format=NV12"})
    p.link("conv2", "caps_sys")
    p.add("nvv4l2h264enc", "enc", {
        "bitrate":        8000000,
        "iframeinterval": 25,
        "idrinterval":    25,
    })
    p.link("caps_sys", "enc")

    p.add("h264parse", "parse", {})
    p.link("enc", "parse")

    p.add("mp4mux", "mp4mux", {})
    p.link("parse", "mp4mux")

    p.add("filesink", "sink", {"location": output_file, "sync": False, "async": False})
    p.link("mp4mux", "sink")

    return p


def watcher_thread(model, conf, n_cams, pipeline, flt, active, stop_event):
    last_mtime = CONFIG_PATH.stat().st_mtime

    while not stop_event.is_set():
        time.sleep(1.0)
        try:
            mtime = CONFIG_PATH.stat().st_mtime
        except FileNotFoundError:
            continue
        if mtime == last_mtime:
            continue
        last_mtime = mtime
        time.sleep(0.3)

        try:
            _, _, _, camera_prompts, _ = read_config()
        except Exception as e:
            print(f"[watcher] error reading config: {e}", flush=True)
            continue

        print(f"\n[watcher] config change -> prompts={camera_prompts}", flush=True)
        m, cam_map, union = pick_engine(model, camera_prompts, active[0]["input"]["size"])
        if m is None:
            print(f"[watcher] ERROR: no engine under {model['engines']} has the classes {union} "
                  f"(input size {active[0]['input']['size']}); keeping {active[0]['folder']} and the previous classes", flush=True)
            continue
        labels = m["classes"]["labels"]
        if m["folder"] == active[0]["folder"]:
            print(f"[watcher] {m['folder']} still fits -> only updating the per-camera filter", flush=True)
            flt.update(labels, cam_map)
            continue
        if n_cams > m["max_batch"]:
            print(f"[watcher] ERROR: {m['folder']} takes at most {m['max_batch']} cameras; keeping {active[0]['folder']}", flush=True)
            continue
        infer_config = engines.write_infer_config(m, n_cams, conf, len(labels))
        flt.update(labels, cam_map)
        try:
            pipeline["infer"].set({"config-file-path": infer_config})
            print(f"[watcher] swapped engine -> {m['folder']} ({infer_config})", flush=True)
        except Exception as e:
            print(f"[watcher] set() RAISED: {e!r}", flush=True)
        active[0] = m


def main():
    sources, model, conf, camera_prompts, pcfg = read_config()
    if not sources:
        sys.exit("ERROR: [sources] urls is empty")

    m, cam_map, union = pick_engine(model, camera_prompts)
    if m is None:
        sys.exit(f"ERROR: no engine under {model['engines']} has the classes {union}: export one first")
    if len(sources) > m["max_batch"]:
        sys.exit(f"ERROR: {len(sources)} cameras > max_batch {m['max_batch']} of {m['folder']}")
    labels = m["classes"]["labels"]
    print(f"[ds9] {len(sources)} cams  prompts={camera_prompts}")
    print(f"[ds9] engine: {m['folder']}  labels={labels}  cam->cls_id: {cam_map}")
    infer_config = engines.write_infer_config(m, len(sources), conf, len(labels))

    default_out = f"output/baked_{'_'.join(engines.norm(c).replace(' ', '-') for c in union)}_{time.strftime('%Y%m%d_%H%M%S')}.mp4"
    output_file = str(_HERE / (pcfg["output_file"] or default_out))
    os.makedirs(os.path.dirname(output_file), exist_ok=True)

    flt = PerCameraFilter(labels, cam_map)
    pipeline = build_pipeline(sources, pcfg["width"], pcfg["height"], pcfg["infer_interval"],
                               infer_config, flt, output_file)

    pipeline_done = threading.Event()
    stop_called   = threading.Event()
    stop_watcher  = threading.Event()
    active = [m]

    def _run():
        pipeline.start().wait()
        pipeline_done.set()

    def _shutdown(sig, frame):
        if not stop_called.is_set():
            stop_called.set()
            stop_watcher.set()
            print("\n[ds9] Flushing 10s before stop...")
            time.sleep(10)
            pipeline.stop()

    signal.signal(signal.SIGINT,  _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    run_seconds = pcfg["run_seconds"]
    dur = f"{run_seconds}s" if run_seconds else "∞"
    print(f"[ds9] interval={pcfg['infer_interval']}  run={dur}  → {output_file}")
    print(f"[ds9] edit {CONFIG_PATH} while running to hot-swap prompts. Ctrl+C to stop.")

    threading.Thread(target=_run, daemon=True).start()
    watcher = threading.Thread(target=watcher_thread, daemon=True, args=(
        model, conf, len(sources), pipeline, flt, active, stop_watcher))
    watcher.start()

    t0 = time.time()

    def _timer():
        if not run_seconds:
            return
        for elapsed in range(1, run_seconds + 1):
            if pipeline_done.is_set() or stop_called.is_set():
                return
            time.sleep(1)
            if elapsed % 10 == 0 or elapsed == run_seconds:
                print(f"[ds9] {elapsed}/{run_seconds}s", flush=True)
        if not stop_called.is_set():
            stop_called.set()
            stop_watcher.set()
            print("[ds9] Time up, flushing 10s before stop...")
            time.sleep(10)
            pipeline.stop()

    threading.Thread(target=_timer, daemon=True).start()
    pipeline_done.wait()

    size_mb = os.path.getsize(output_file) / 1e6 if os.path.exists(output_file) else 0
    print(f"[ds9] Done → {output_file}  ({size_mb:.1f} MB, {time.time()-t0:.1f}s)")

    recovered = output_file.replace(".mp4", "_fixed.mp4")
    ret = os.system(
        f"ffmpeg -y -fflags +discardcorrupt+igndts -i {output_file} "
        f"-c:v libx264 -preset fast -crf 23 -movflags +faststart {recovered} 2>/dev/null"
    )
    if ret == 0 and os.path.exists(recovered):
        os.replace(recovered, output_file)
        print(f"[ds9] Re-encoded → {output_file}  ({os.path.getsize(output_file)/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
