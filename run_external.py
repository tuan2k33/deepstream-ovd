#!/usr/bin/env python3
import configparser
import ctypes
import os
import signal
import sys
import threading
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

import torch

import engines
import run_baked
from text_encoder import TextEncoder

CONFIG_PATH = Path(os.environ.get("DS_CONFIG", str(_HERE / "configs" / "external.txt")))
run_baked.CONFIG_PATH = CONFIG_PATH


def resolve(path):
    return path if os.path.isabs(path) else os.path.normpath(os.path.join(CONFIG_PATH.resolve().parent, path))


def read_config():
    cfg = configparser.ConfigParser(inline_comment_prefixes=("#",))
    cfg.read(CONFIG_PATH)
    sources = [s.strip() for s in cfg.get("sources", "urls").strip().splitlines() if s.strip()]
    plugin = cfg.get("model", "plugin", fallback="").strip()
    model = dict(engine=resolve(cfg.get("model", "engine")), text=resolve(cfg.get("model", "text")), plugin=resolve(plugin) if plugin else None,
                 conf=cfg.getfloat("model", "conf", fallback=0.4))
    default = [c.strip() for c in cfg.get("model", "classes", fallback="object").split(",") if c.strip()]
    prompts = {}
    for i in range(len(sources)):
        sec = f"cam{i}"
        prompts[i] = [c.strip() for c in cfg.get(sec, "classes").split(",") if c.strip()] if cfg.has_section(sec) and cfg.get(sec, "classes", fallback="") else default
    pcfg = dict(width=cfg.getint("pipeline", "width", fallback=1280), height=cfg.getint("pipeline", "height", fallback=720),
                infer_interval=cfg.getint("pipeline", "infer_interval", fallback=5), run_seconds=cfg.getint("pipeline", "run_seconds", fallback=0),
                output_file=cfg.get("pipeline", "output_file", fallback=""))
    return sources, model, prompts, pcfg


class Classes:
    def __init__(self, lib, encoder, slots, mod):
        self.lib, self.encoder, self.slots, self.mod = lib, encoder, slots, mod

    def apply(self, prompts):
        union = engines.camera_union(prompts)
        if len(union) > self.slots:
            raise ValueError(f"{len(union)} classes {union}, the engine has {self.slots} slots")
        t0 = time.perf_counter()
        feat, mask = self.encoder.encode(union)
        t1 = time.perf_counter()
        feat, mask = feat.contiguous(), mask.contiguous()
        torch.cuda.current_stream().synchronize()
        rc = self.lib.ovd_set_text(feat.data_ptr(), mask.data_ptr(), len(union))
        t2 = time.perf_counter()
        if rc != 0:
            raise RuntimeError(f"ovd_set_text returned {rc}")
        gen = self.lib.ovd_text_version() % self.mod
        labels = union + [f"slot{i}" for i in range(len(union), self.slots)]
        print(f"[external] classes {union} (generation {gen}): encode {1e3 * (t1 - t0):.1f} ms, ovd_set_text {1e3 * (t2 - t1):.2f} ms", flush=True)
        return gen, labels, engines.class_ids(labels, prompts)


class FrameLog(run_baked.PerCameraFilter):
    """class_id = gen * stride + slot (manifest classes.external.generation): each generation keeps the labels and camera filter it was set with, so a
    detection is named from the classes its features came from. stride 0: a plain baked engine, class_id = slot."""

    def __init__(self, labels, cam_map, stride=0, gen=0):
        super().__init__({gen: labels}, {gen: cam_map})
        self.stride = stride
        self.times = []

    def set_generation(self, gen, labels, cam_map):
        with self.lock:
            self.union = {**self.union, gen: labels}
            self.allow = {**self.allow, gen: cam_map}

    def resolve(self, cam, cls, union, allow):
        gen, slot = divmod(cls, self.stride) if self.stride else (0, cls)
        if gen not in union:
            return str(cls), False
        return super().resolve(cam, slot, union[gen], allow[gen])

    def handle_metadata(self, batch_meta):
        now = time.time()
        for frame_meta in batch_meta.frame_items:
            self.times.append((now, frame_meta.pad_index, frame_meta.frame_number, sum(1 for _ in frame_meta.object_items)))
        super().handle_metadata(batch_meta)


def watcher(classes, flt, stop):
    last = CONFIG_PATH.stat().st_mtime
    while not stop.is_set():
        time.sleep(0.2)
        try:
            mtime = CONFIG_PATH.stat().st_mtime
        except FileNotFoundError:
            continue
        if mtime == last:
            continue
        last = mtime
        time.sleep(0.1)
        t0 = time.time()
        try:
            _, _, prompts, _ = read_config()
            gen, labels, cam_map = classes.apply(prompts)
        except Exception as e:
            print(f"[watcher] ERROR {e!r}; keeping the previous classes", flush=True)
            continue
        flt.set_generation(gen, labels, cam_map)
        print(f"[watcher] t={t0:.3f} config change applied in {1e3 * (time.time() - t0):.1f} ms -> {prompts}", flush=True)


def main():
    sources, model, prompts, pcfg = read_config()
    m = engines.load(model["engine"])
    ext = m["classes"].get("external")
    if ext:
        gen_spec = ext.get("generation")
        if not gen_spec:
            sys.exit(f"ERROR: {m['folder']} has no classes.external.generation (an engine from before the generation tag): re-export it")
        plugin = model["plugin"] or os.path.join(m["folder"], ext["plugin"])
        lib = ctypes.CDLL(plugin, mode=ctypes.RTLD_GLOBAL)
        lib.ovd_set_text.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
        lib.ovd_text_version.restype = ctypes.c_ulonglong
        encoder = TextEncoder(engines.load(model["text"]), keep=False)
        classes = Classes(lib, encoder, ext["slots"], gen_spec["mod"])
        gen, labels, cam_map = classes.apply(prompts)
        flt, num_classes = FrameLog(labels, cam_map, gen_spec["stride"], gen), gen_spec["mod"] * gen_spec["stride"]
    else:
        classes, labels = None, m["classes"]["labels"]
        cam_map = engines.class_ids(labels, prompts)
        flt, num_classes = FrameLog(labels, cam_map), len(labels)
    infer_config = engines.write_infer_config(m, len(sources), model["conf"], num_classes)
    output_file = str(_HERE / (pcfg["output_file"] or f"output/external_{time.strftime('%Y%m%d_%H%M%S')}.mp4"))
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    pipeline = run_baked.build_pipeline(sources, pcfg["width"], pcfg["height"], pcfg["infer_interval"], infer_config, flt, output_file)
    done, stop = threading.Event(), threading.Event()

    def _run():
        pipeline.start().wait()
        done.set()

    def _shutdown(*_):
        if not stop.is_set():
            stop.set()
            pipeline.stop()

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)
    print(f"[external] {m['folder']} slots={len(labels)} classes={labels} interval={pcfg['infer_interval']} -> {output_file}", flush=True)
    threading.Thread(target=_run, daemon=True).start()
    if classes:
        threading.Thread(target=watcher, args=(classes, flt, stop), daemon=True).start()
    t0 = time.time()
    while not done.is_set():
        time.sleep(0.5)
        if pcfg["run_seconds"] and time.time() - t0 > pcfg["run_seconds"]:
            _shutdown()
            done.wait(30)
            break
    if os.environ.get("OVD_FRAME_LOG"):
        with open(os.environ["OVD_FRAME_LOG"], "w") as f:
            f.writelines(f"{t:.3f},{c},{n},{k}\n" for t, c, n, k in flt.times)
    ts = [t for t, *_ in flt.times]
    if len(ts) > 1:
        span = ts[-1] - ts[0]
        gaps = max(b - a for a, b in zip(ts, ts[1:]))
        print(f"[external] output frames={len(ts)} first->last {span:.1f}s -> {len(ts) / span:.2f} fps total, max gap {gaps:.2f}s", flush=True)


if __name__ == "__main__":
    main()
