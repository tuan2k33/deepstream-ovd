# deepstream-ovd

Multi-camera DeepStream pipelines for open-vocabulary detection and segmentation models (SAM3, Grounding DINO, ...) exported to one engine contract.

An exporter writes TensorRT engines plus a `manifest.json` that follows the engine contract below (`ovd/1` for class mode `baked`, `ovd/2` for `text`; this README is their canonical definition). The pipelines here read only that manifest: they do not know which model built the engine. They read RTSP or `file://` sources, run one shared `nvinfer` + NvSORT tracker, draw boxes and instance masks, and write an annotated H264 mp4 to `output/`. Both change the classes while running when you edit their config file.

Exporters: SAM3-Edge (https://github.com/tuan2k33/SAM3-Edge).

**Tested on:** DeepStream 9.2 + pyservicemaker, TensorRT 11.5, Python 3.14, CUDA 13, one environment (RTX 3050 Ti 4 GB, WSL2), with SAM3 engines, on file sources and on fake RTSP sources (`rtspt://`). DeepStream 9.2 is released for TensorRT 10.16 + Python 3.12: `setup/trt11.sh` rebuilds the parts that depend on those versions (no sudo).

| | `run_baked.py` | `run_text.py` |
|---|---|---|
| Engine | class mode `baked` (`ovd/1`): classes fixed in the engine, one engine per class set | class mode `text` (`ovd/2`): K class slots filled at runtime through the exporter's TensorRT plugin, any classes |
| Config | `configs/baked.txt` | `configs/text.txt` |
| Changing the classes | moves to another engine that already exists under `engines`, or only updates the per-camera filter if the current engine has them; never builds one | the shared text encoder encodes the new classes and the plugin takes them for the next batch: classes seen before show in about 0.5 s, new ones in about 8 s (the encoder engine is loaded for that and freed), no stall, no reload and no wrong labels |
| Limits | cost grows with the number of classes in the engine | up to K classes (the union over the cameras); what an unused slot costs is up to the engine (SAM3-Edge engines run only 1, 2, 4, ... or K slots, the smallest that holds your classes) |

## Quick start

```bash
bash setup/trt11.sh          # once: DeepStream 9.2 for TensorRT 11 + this Python in ~/.dev/deepstream, and the parser parser/libovd_parser.so
source setup/env.sh          # in every shell that runs a pipeline
.venv/bin/python run_baked.py          # or run_text.py; edit configs/baked.txt or configs/text.txt first
```

Python needs `tensorrt`, `numpy`, `pyyaml`, `torch` and `tokenizers` + `huggingface_hub` (for `run_text.py`); `pyservicemaker` comes from DeepStream (`setup/env.sh` puts the build of `setup/trt11.sh` on `PYTHONPATH`). Also needed: `ffmpeg`.

`setup/trt11.sh` rebuilds DeepStream's `nvinfer` libraries and `pyservicemaker` only if they are not built yet (`OVD_REBUILD=1` forces it); it always rebuilds the parser `parser/libovd_parser.so`. `OVD_DS_HOME` moves the DeepStream folder from `~/.dev/deepstream`. In short: `nvinfer` and its logger are recompiled against TensorRT 11 (the build-an-engine code TensorRT 11 removed is skipped), the closed tracker is pointed at TensorRT 11 with a symlink, NVIDIA's `libnvv4l2.so` stands in for the system `libv4l2` without root, and the `pyservicemaker` binding is patched for pybind11 on Python 3.14.

**A stock DeepStream install** (`/opt/nvidia/deepstream/deepstream`, its own TensorRT 10 and Python 3.12) also works: build the engines on that machine (an engine only loads in the TensorRT version that built it) and build the parser yourself:

```bash
g++ -shared -fPIC -O2 -std=c++17 -o parser/libovd_parser.so parser/ovd_parser.cpp \
    -I/opt/nvidia/deepstream/deepstream/includes -I/usr/local/cuda/include
```

All `gpu-id` properties stay `0`; pick the GPU with `CUDA_VISIBLE_DEVICES=N`. On WSL2 set `DS_NVBUF_MEMTYPE=1` (`setup/env.sh` does). `DS_CONFIG` overrides the config file.

## Engine contract `ovd/1` (class mode `baked`)

An engine folder holds the TensorRT engine(s) and `manifest.json`:

```json
{
  "contract": "ovd/1",
  "model": "sam3",
  "engine": "sam3.engine",
  "input": {"name": "pixel_values", "size": 420, "color": "RGB", "resize": "stretch", "mean": 127.5, "scale": 0.00784313725490196},
  "outputs": {"detections": "detections", "masks": "masks"},
  "max_batch": 16,
  "classes": {"mode": "baked", "labels": ["car", "truck"]},
  "source": {"exporter": "SAM3-Edge export.py", "mode": "baked", "checkpoint": "facebook/sam3", "fix": true, "prune": []}
}
```

| Field | Meaning |
|---|---|
| `contract` | `ovd/1` |
| `model` | free name of the model family (`sam3`, ...) |
| `engine` | the engine that runs on images, relative to the folder |
| `input` | the image input: tensor `name`, fp32 `[B,3,height,width]`, `width` and `height` in pixels (a square input also has `size` = both; older manifests have only `size`), `color` `RGB` (or `BGR`), `resize` `stretch` (plain resize to width x height, no letterbox), value fed = `(pixel - mean) * scale` on 0-255 pixels |
| `outputs.detections` | `[B,N,6]` fp16 or fp32 = `x1 y1 x2 y2 score class`, in pixels of the width x height input, clamped to it; `class` is the class index (into `labels`) |
| `outputs.masks` | optional, `[B,N,h,w]` fp16 or fp32 probabilities in [0,1]; row i belongs to detection row i and covers the whole input image (not the box) |
| `max_batch` | largest batch of the engine's profile (cameras per `nvinfer`) |
| `classes.mode` | `baked` |
| `classes.labels` | the class names, in slot order |
| `source` | how the engine was made; informational |

## Engine contract `ovd/2` (class mode `text`)

An `ovd/2` engine is an `ovd/1` engine whose K class slots are not constants: a TensorRT plugin that ships in the engine folder holds their text features, and the app fills it at runtime. The engine runs in stock `nvinfer` at baked speed, and a class change needs no rebuild and no reload. The text encoder that turns class names into features is a separate engine, shared by every `ovd/2` engine of the same model.

```json
{
  "contract": "ovd/2",
  "model": "sam3",
  "engine": "sam3.engine",
  "input": {"name": "pixel_values", "size": 672, "width": 672, "height": 672, "color": "RGB", "resize": "stretch", "mean": 127.5, "scale": 0.00784313725490196},
  "outputs": {"detections": "detections", "masks": "masks"},
  "max_batch": 4,
  "classes": {
    "mode": "text", "slots": 4, "max_len": 32, "dim": 256,
    "plugin": "libovd_text.so", "set": "ovd_set_text", "version": "ovd_text_version",
    "generation": {"mod": 8, "stride": 4},
    "text_encoder": {"engine": "../sam3_text_encoder/text_encoder.engine", "tokenizer": "facebook/sam3",
                     "inputs": {"ids": "input_ids", "mask": "attention_mask"}, "outputs": {"features": "text_features", "mask": "text_mask"}}
  },
  "source": {"exporter": "SAM3-Edge export.py", "mode": "text", "checkpoint": "facebook/sam3", "fix": true, "prune": []}
}
```

| Field | Meaning |
|---|---|
| `contract`, `model`, `engine`, `input`, `outputs`, `max_batch`, `source` | as in `ovd/1`; N = `slots` x Q detection rows |
| `classes.mode` | `text` |
| `classes.slots` | K, the number of class slots; slot k fills detection rows k x Q .. (k+1) x Q - 1 |
| `classes.max_len`, `dim` | tokens per class, feature size |
| `classes.plugin` | the TensorRT plugin library, relative to the folder; load it with `RTLD_GLOBAL` before the engine is deserialized |
| `classes.set` | its C function `int set(const void* features, const void* mask, int k)`: fp16 `[k,max_len,dim]` and bool `[k,max_len]`, host or device pointers, k <= K; slots k..K-1 score 0; returns 0 on success |
| `classes.version` | `unsigned long long version()`: +1 per `set` |
| `classes.generation` | `{mod, stride}`: the `class` column is `version() % mod * stride + slot`, with the version of the features that inference read, so the app names a detection from the classes it was computed with |
| `classes.text_encoder` | `engine` (relative to the folder; may sit in a shared folder), `tokenizer` (a Hugging Face tokenizer: repo id from the local cache or a local folder with `tokenizer.json`; padded and truncated to `max_len`), `inputs.ids`/`inputs.mask` int64 `[B,max_len]`, `outputs.features` fp16 `[B,max_len,dim]` / `outputs.mask` bool `[B,max_len]` |

## How it works

**baked.** The engine takes only an image and runs in `nvinfer` like any detector. Cameras with different classes share one engine: `run_baked.py` takes the union of every camera's classes and picks, under the `engines` folder, the engine whose manifest `labels` contain all of them (the one with the fewest labels; `size` and `model` narrow the choice). Each camera then keeps only its own classes. When the config changes, it picks again: the same engine updates only the per-camera filter; another one is swapped in through `nvinfer`'s `config-file-path` without a restart; if none has the classes, it logs an error and keeps the current engine and classes. It never builds an engine: export the class sets you need beforehand.

```
run_baked.py
  N x nvurisrcbin -> nvstreammux -> nvinfer (interval) -> nvtracker
    -> PerCameraFilter (each camera's own classes) -> tiler -> nvdsosd -> nvv4l2h264enc -> mp4
```

**text.** The engine runs in `nvinfer` like a baked one. `run_text.py` loads the plugin from the engine folder before `nvinfer` reads the engine, takes the union of every camera's classes, encodes the ones it has not seen with the shared text encoder (it loads the 711 MB encoder engine for that and frees it again unless `keep_text_encoder = true`) and calls the plugin's `set`. On a config change it does the same: the next inference uses the new features, and the generation in the `class` column tells the per-camera filter which labels and camera filter belong to each detection, so no label is wrong during the switch. An empty class list is prompt-free: one learned `object` slot (`prompts/object.pt`) that finds objects of any class.

```
run_text.py
  N x nvurisrcbin -> nvstreammux -> nvinfer (K-slot engine + plugin) -> nvtracker
    -> PerCameraFilter (labels per generation, each camera's own classes) -> tiler -> nvdsosd -> nvv4l2h264enc -> mp4
```

Both write their `nvinfer` config to `output/nvinfer/` from the manifest. The parser (`OvdParseBoxesMasks`, or `OvdParseBoxes` for an engine without masks) keeps detections over the score threshold, runs NMS within each class, and resamples each mask bilinearly over its box.

## Configs

`configs/baked.txt`:

```ini
[sources]
urls =
    rtsp://user:pass@192.168.1.10:554
    rtsp://user:pass@192.168.1.11:554

[model]
engines = /path/to/engines
classes = truck, car
conf = 0.4

[cam0]
classes = truck

[cam1]
classes = car

[pipeline]
width = 1920
height = 1080
infer_interval = 5
run_seconds = 0
output_file =
```

`configs/text.txt`:

```ini
[sources]
urls =
    rtsp://user:pass@192.168.1.10:554
    rtsp://user:pass@192.168.1.11:554

[model]
engine = /path/to/engines/sam3_672_text4
conf = 0.4
keep_text_encoder = false

[cam0]
classes = forklift, person

[cam1]
classes = spilled liquid on the floor

[pipeline]
width = 1280
height = 720
infer_interval = 5
run_seconds = 60
```

| Field | Meaning |
|---|---|
| `urls` | one source per line: `rtsp://`, `rtspt://` (RTSP over TCP, use it if the picture breaks up) or `file:///abs/path.mp4` |
| `engines` | baked: the folder holding engine folders (each with `manifest.json`), relative to the config file |
| `model`, `size` | baked, optional: only engines with this manifest `model` / input size (`S` or `WxH`) |
| `engine` | text: the engine folder, relative to the config file |
| `plugin` | text, optional: another build of the plugin library instead of the one in the engine folder |
| `conf` | score threshold |
| `masks` | baked, default `true`: draw instance masks (`false` is faster: the parser skips them) |
| `keep_text_encoder` | text, default `false`: keep the text encoder engine (711 MB) loaded; `false` loads it only when a new class appears |
| `classes` | comma-separated class names; under `[model]` the fallback, under `[camN]` that camera's; text: empty is prompt-free, one learned `object` slot (`prompts/object.pt`) that finds objects of any class |
| `width` / `height` | pipeline resolution, every source is scaled to it |
| `infer_interval` | infer every N+1 frames, the tracker fills the rest (masks are drawn on inferred frames only) |
| `run_seconds` | stop after N seconds; 0 = until Ctrl+C |
| `output_file` | default: a timestamped file in `output/` |

Do not commit a config that holds camera credentials.

## Good to know

- **The input size is fixed per engine.** A live swap needs the same size, so `run_baked.py` only swaps between engines of the size it started with.
- **After a class change**, tracks from before it keep their old class number for a few seconds, so labels can be wrong during the transition.
- **Testing without cameras:** `/usr/bin/python3 test/rtsp_serve.py output/video/street_long.mp4 2` serves `rtspt://127.0.0.1:8554/cam0` and `cam1` from an H264 mp4 (system Python, it uses `libgstrtspserver`).
- **Parser unit test** (no DeepStream needed): `g++ -std=c++17 -I parser/stub parser/test_parser.cpp -o output/test_parser && output/test_parser`.

## Layout

```
deepstream-ovd/
├── run_baked.py      # pipeline for class mode baked
├── run_text.py       # pipeline for class mode text (plugin slots, live classes)
├── engines.py        # reads manifest.json (ovd/1, ovd/2), picks baked engines, writes the nvinfer configs
├── text_encoder.py   # text: Hugging Face tokenizer + text-encoder engine, loaded on demand
├── colors.py         # box and mask colour per object: hue from the class, shade from the track
├── configs/          # baked.txt, text.txt, tracker.yml (NvSORT)
├── prompts/          # object.pt, the learned prompt-free embedding
├── parser/           # ovd_parser.cpp (the parser), test_parser.cpp, stub/ (header stand-in for the test)
├── setup/            # trt11.sh (DeepStream 9.2 for TensorRT 11 + Python 3.14), env.sh, the patch scripts
├── test/             # rtsp_serve.py: fake RTSP cameras
└── output/           # videos, nvinfer configs (not in git)
```

## History

Split from SAM3-Edge on 2026-12-20.

## AI Disclosure

Parts of the code, the tests and the documentation in this repository were written with the help of an AI coding assistant (Claude Code), under the author's direction and review.

## License

The code in this repository is dual-licensed under the [Apache License 2.0](LICENSE-APACHE) or the [MIT License](LICENSE-MIT), at your option. It contains no model weights; models come under their own licenses. DeepStream, TensorRT and CUDA are NVIDIA's and come under their own licenses (`setup/` patches your local copy of the DeepStream sources and redistributes none of them).

This is a personal project, not affiliated with or endorsed by any company.
