#!/usr/bin/env python3
import configparser
import glob
import math
import os
import signal
import sys
import threading
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from pyservicemaker import Pipeline, BatchMetadataOperator, Probe

import engines
from text_encoder import TextEncoder

HIDDEN_MASK_THRESHOLD = 2.0
CLASS_STRIDE = 16
GEN_MOD = 8
TRACKER_LIB = os.environ.get("DS_ROOT", "/opt/nvidia/deepstream/deepstream") + "/lib/libnvds_nvmultiobjecttracker.so"
CONFIG_PATH = Path(os.environ.get("DS_CONFIG", str(_HERE / "configs" / "text.txt")))
SNAPSHOT = f"/dev/shm/ovd_{os.getpid()}_"
os.environ["OVD_SNAPSHOT_PREFIX"] = SNAPSHOT


def split_classes(prompt):
    return [c.strip() for c in prompt.split(",") if c.strip()]


def load_engine():
    cfg = configparser.ConfigParser(inline_comment_prefixes=("#",))
    cfg.read(CONFIG_PATH)
    folder = cfg.get("model", "engine")
    folder = folder if os.path.isabs(folder) else os.path.normpath(os.path.join(CONFIG_PATH.resolve().parent, folder))
    m = engines.load(folder)
    if m["classes"].get("mode") != "text":
        sys.exit(f"ERROR: {folder} has class mode {m['classes'].get('mode')!r}; this pipeline needs a text engine")
    return m


M = load_engine()
K_MAX, MAX_SOURCES = M["classes"]["k_max"], M["max_batch"]
if K_MAX > CLASS_STRIDE:
    sys.exit(f"ERROR: k_max {K_MAX} > {CLASS_STRIDE}, the class id stride of the parser")


def nvinfer_live_inputs():
    lib = Path(os.environ.get("DS_ROOT", "/opt/nvidia/deepstream/deepstream")) / "lib" / "libnvds_infer.so"
    try:
        return b"NvDsInferUpdateInputLayers" in lib.read_bytes()
    except OSError:
        return False


if not nvinfer_live_inputs():
    sys.exit("ERROR: this DeepStream's libnvds_infer.so lacks the live text-input patch (setup/patch_nvdsinfer_inputs.py), so a prompt change would never reach the engine. "
             "Rebuild it: OVD_REBUILD=1 bash setup/trt11.sh")


def tracker_available():
    import ctypes
    if not os.path.exists(TRACKER_LIB):
        return False
    try:
        ctypes.CDLL(TRACKER_LIB)
        return True
    except OSError:
        return False


def read_config():
    cfg = configparser.ConfigParser(inline_comment_prefixes=("#",))
    cfg.read(CONFIG_PATH)
    sources = [s.strip() for s in cfg.get("sources", "urls").strip().splitlines() if s.strip()]
    if len(sources) > MAX_SOURCES:
        sys.exit(f"ERROR: {len(sources)} cameras > MAX_SOURCES={MAX_SOURCES} "
                  f"(max_batch of {M['folder']})")
    conf = cfg.getfloat("model", "conf", fallback=0.3)

    camera_prompts = {}
    for i in range(len(sources)):
        sec = f"cam{i}"
        if not cfg.has_section(sec) or not cfg.get(sec, "prompt", fallback=""):
            sys.exit(f"ERROR: the config is missing [{sec}]/prompt")
        camera_prompts[i] = split_classes(cfg.get(sec, "prompt"))
        if not camera_prompts[i]:
            sys.exit(f"ERROR: the config [{sec}]/prompt has no class")
    union = engines.camera_union(camera_prompts)
    if len(union) > K_MAX:
        sys.exit(f"ERROR: the cameras ask for {len(union)} different classes {union} > K_MAX={K_MAX} "
                  f"(class slots of {M['folder']}, shared by all cameras)")

    pcfg = dict(
        width=cfg.getint("pipeline", "width", fallback=1280),
        height=cfg.getint("pipeline", "height", fallback=720),
        infer_interval=cfg.getint("pipeline", "infer_interval", fallback=5),
        run_seconds=cfg.getint("pipeline", "run_seconds", fallback=0),
        output_file=cfg.get("pipeline", "output_file", fallback=""),
    )
    return sources, conf, camera_prompts, pcfg


class PromptLabeler(BatchMetadataOperator):
    def __init__(self, camera_prompts):
        super().__init__()
        self.lock = threading.Lock()
        self.prompts = dict(camera_prompts)
        self.unions = {0: engines.camera_union(camera_prompts)}
        self.last_conf = {}

    def update(self, camera_prompts, gen=None):
        with self.lock:
            self.prompts = dict(camera_prompts)
            if gen is not None:
                self.unions[gen % GEN_MOD] = engines.camera_union(camera_prompts)

    def handle_metadata(self, batch_meta):
        with self.lock:
            prompts = self.prompts
            unions = dict(self.unions)
        for frame_meta in batch_meta.frame_items:
            cam = frame_meta.pad_index
            classes = prompts.get(cam, [])
            prev = self.last_conf.get(cam, {})
            cur = {}
            confs = []
            for obj in frame_meta.object_items:
                conf = float(obj.confidence)
                union = unions.get(int(obj.class_id) // CLASS_STRIDE % GEN_MOD, [])
                cls = int(obj.class_id) % CLASS_STRIDE
                name = union[cls] if cls < len(union) else "?"
                if name not in classes:
                    obj.rect_params.border_width = 0
                    obj.rect_params.has_bg_color = 0
                    obj.text_params.display_text = ""
                    obj.text_params.set_bg_clr = 0
                    obj.mask_params.threshold = HIDDEN_MASK_THRESHOLD
                    continue
                shown = conf if conf > 0.05 else prev.get(obj.object_id)
                cur[obj.object_id] = shown
                obj.text_params.display_text = f"{name} {shown:.2f}" if shown else name
                confs.append(conf)
            self.last_conf[cam] = cur
            if confs:
                print(f"  cam{cam} {classes} #{frame_meta.frame_number}: "
                      f"×{len(confs)} avg={sum(confs)/len(confs):.2f} max={max(confs):.2f}", flush=True)


def build_pipeline(sources, width, height, infer_interval, infer_config, lbl, output_file):
    p = Pipeline("ovd-text")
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
        print("[open] WARNING: nvtracker not usable (missing libmosquitto.so.1 -> "
              "`sudo apt install -y libmosquitto1`). Running without a tracker, interval=0.")
    p.attach(last, Probe("prompt_labeler", lbl))

    n = len(sources)
    cols = math.ceil(math.sqrt(n))
    rows = math.ceil(n / cols)
    p.add("nvmultistreamtiler", "tiler", {"rows": rows, "columns": cols, "width": width, "height": height})
    p.link(last, "tiler")

    p.add("nvvideoconvert", "conv1", {})
    p.link("tiler", "conv1")
    p.add("nvdsosd", "osd", {"process-mode": 0, "display-text": True, "display-mask": True})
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


def watcher_thread(encoder, lbl, active_prompts_box, gen_box, stop_event):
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
            _, _, camera_prompts, _ = read_config()
        except SystemExit as e:
            print(f"[watcher] error reading config: {e}", flush=True)
            continue

        if camera_prompts == active_prompts_box[0]:
            continue

        print(f"\n[watcher] config change -> prompts={camera_prompts}", flush=True)
        t0 = time.time()
        union = engines.camera_union(camera_prompts)
        if union == engines.camera_union(active_prompts_box[0]):
            lbl.update(camera_prompts)
            active_prompts_box[0] = camera_prompts
            continue
        gen_box[0] += 1
        lbl.update(camera_prompts, gen_box[0])
        encoder.write_snapshot(union, SNAPSHOT, gen_box[0])
        print(f"[watcher] snapshot generation {gen_box[0]} written ({time.time()-t0:.2f}s), applied by the next batch", flush=True)
        active_prompts_box[0] = camera_prompts


def main():
    sources, conf, camera_prompts, pcfg = read_config()
    if not sources:
        sys.exit("ERROR: the config [sources]/urls is empty")

    print(f"[open] {len(sources)} cams  prompts={camera_prompts}")
    print(f"[open] engine: {M['folder']}  k_max={K_MAX}  max_batch={MAX_SOURCES}")

    encoder = TextEncoder(M)
    encoder.write_snapshot(engines.camera_union(camera_prompts), SNAPSHOT, 0)
    infer_config = engines.write_infer_config(M, len(sources), conf, CLASS_STRIDE * GEN_MOD)
    print(f"[open] snapshot written ({SNAPSHOT}*), infer config: {infer_config}")

    default_out = f"output/text_{time.strftime('%Y%m%d_%H%M%S')}.mp4"
    output_file = str(_HERE / (pcfg["output_file"] or default_out))
    os.makedirs(os.path.dirname(output_file), exist_ok=True)

    lbl = PromptLabeler(camera_prompts)
    pipeline = build_pipeline(sources, pcfg["width"], pcfg["height"], pcfg["infer_interval"],
                               infer_config, lbl, output_file)

    pipeline_done = threading.Event()
    stop_called   = threading.Event()
    stop_watcher  = threading.Event()
    active_prompts_box = [camera_prompts]
    gen_box = [0]

    def _run():
        pipeline.start().wait()
        pipeline_done.set()

    def _shutdown(sig, frame):
        if not stop_called.is_set():
            stop_called.set()
            stop_watcher.set()
            print("\n[open] Flushing 10s before stop...")
            time.sleep(10)
            pipeline.stop()

    signal.signal(signal.SIGINT,  _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    run_seconds = pcfg["run_seconds"]
    dur = f"{run_seconds}s" if run_seconds else "∞"
    print(f"[open] interval={pcfg['infer_interval']}  run={dur}  → {output_file}")
    print(f"[open] edit {CONFIG_PATH} while running to hot-swap prompts. Ctrl+C to stop.")

    threading.Thread(target=_run, daemon=True).start()
    watcher = threading.Thread(target=watcher_thread, daemon=True, args=(
        encoder, lbl, active_prompts_box, gen_box, stop_watcher))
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
                print(f"[open] {elapsed}/{run_seconds}s", flush=True)
        if not stop_called.is_set():
            stop_called.set()
            stop_watcher.set()
            print("[open] Time up, flushing 10s before stop...")
            time.sleep(10)
            pipeline.stop()

    threading.Thread(target=_timer, daemon=True).start()
    pipeline_done.wait()

    for f in glob.glob(SNAPSHOT + "*"):
        os.remove(f)
    size_mb = os.path.getsize(output_file) / 1e6 if os.path.exists(output_file) else 0
    print(f"[open] Done → {output_file}  ({size_mb:.1f} MB, {time.time()-t0:.1f}s)")

    recovered = output_file.replace(".mp4", "_fixed.mp4")
    ret = os.system(
        f"ffmpeg -y -fflags +discardcorrupt+igndts -i {output_file} "
        f"-c:v libx264 -preset fast -crf 23 -movflags +faststart {recovered} 2>/dev/null"
    )
    if ret == 0 and os.path.exists(recovered):
        os.replace(recovered, output_file)
        print(f"[open] Re-encoded → {output_file}  ({os.path.getsize(output_file)/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
