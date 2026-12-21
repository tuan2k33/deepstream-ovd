# deepstream-ovd

Multi-camera DeepStream pipelines for open-vocabulary detection and segmentation models (SAM3, Grounding DINO, ...) exported to one engine contract.

An exporter writes TensorRT engines plus a `manifest.json` that follows the engine contract below (`ovd/1` for class mode `baked`, `ovd/2` for `text`; this README is their canonical definition). The pipelines here read only that manifest: they do not know which model built the engine. They read RTSP or `file://` sources, run one shared `nvinfer` + NvSORT tracker, draw boxes and instance masks, and write an annotated H264 mp4 to `output/`. Both change the classes while running when you edit their config file.

Exporters: SAM3-Edge (https://github.com/tuan2k33/SAM3-Edge).

**Tested on:** DeepStream 9.2 + pyservicemaker, TensorRT 11.5, Python 3.14, CUDA 13, one environment (RTX 3050 Ti 4 GB, WSL2), with SAM3 engines, on file sources and on fake RTSP sources (`rtspt://`). DeepStream 9.2 is released for TensorRT 10.16 + Python 3.12: `setup/trt11.sh` rebuilds the parts that depend on those versions (no sudo).

| | `run_baked.py` | `run_text.py` |
|---|---|---|
| Engine | class mode `baked` (`ovd/1`): classes fixed in the engine, one engine per class set | class mode `text` (`ovd/2`): classes are runtime inputs; a backbone, a head and a text encoder engine for any classes |
| Config | `configs/baked.txt` | `configs/text.txt` |
| Changing the classes | moves to another engine that already exists under `engines`, or only updates the per-camera filter if the current engine has them; never builds one | the text encoder encodes the new classes and the next batch uses them: classes seen before show in about 0.5 s (encode 0.01 s, the rest is the config poll and the pipeline), new ones in about 6.5 s (the encoder engine is loaded for that and freed), no stall and no wrong labels |
| Limits | cost grows with the number of classes in the engine | up to `head.max_rows` classes summed over the cameras, up to `backbone.max_batch` cameras; cost grows with the classes in use |

## Quick start

```bash
bash setup/trt11.sh          # once: DeepStream 9.2 for TensorRT 11 + this Python in ~/.dev/deepstream, and the parser parser/libovd_parser.so
source setup/env.sh          # in every shell that runs a pipeline
.venv/bin/python run_baked.py          # or run_text.py; edit configs/baked.txt or configs/text.txt first
```

Python needs `tensorrt`, `numpy`, `pyyaml`, `torch` and `tokenizers` + `huggingface_hub` (for `run_text.py`); `pyservicemaker` comes from DeepStream (`setup/env.sh` puts the build of `setup/trt11.sh` on `PYTHONPATH`). Also needed: `ffmpeg`.

`setup/trt11.sh` rebuilds DeepStream's `nvinfer` libraries and `pyservicemaker` only if they are not built yet (`OVD_REBUILD=1` forces it); it always rebuilds the parsers (`parser/libovd_parser.so` for `baked`, `parser/libovd_none.so` for `text`). `OVD_DS_HOME` moves the DeepStream folder from `~/.dev/deepstream`. In short: `nvinfer` and its logger are recompiled against TensorRT 11 (the build-an-engine code TensorRT 11 removed is skipped), the closed tracker is pointed at TensorRT 11 with a symlink, NVIDIA's `libnvv4l2.so` stands in for the system `libv4l2` without root, and the `pyservicemaker` binding is patched for pybind11 on Python 3.14.

**A stock DeepStream install** (`/opt/nvidia/deepstream/deepstream`, its own TensorRT 10 and Python 3.12) also works: build the engines on that machine (an engine only loads in the TensorRT version that built it) and build the parser yourself:

```bash
g++ -shared -fPIC -O2 -std=c++17 -o parser/libovd_parser.so parser/ovd_parser.cpp \
    -I/opt/nvidia/deepstream/deepstream/includes -I/usr/local/cuda/include
g++ -shared -fPIC -O2 -std=c++17 -o parser/libovd_none.so parser/ovd_none.cpp -I/opt/nvidia/deepstream/deepstream/includes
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
| `classes.external` | optional, external text (prototype): `plugin` (the TensorRT plugin library, relative to the folder; load it with `RTLD_GLOBAL` before the engine), `set` (its C function `int set(const void* features, const void* mask, int k)`: fp16 `[k,max_len,dim]` and bool `[k,max_len]`, host or device pointers), `version` (`unsigned long long version()`, +1 per `set`), `slots` (K), `max_len`, `dim`, `generation` `{mod, stride}`: `class` = `version() % mod * stride + slot`, the version of the features that run read |
| `source` | how the engine was made; informational |

## Engine contract `ovd/2` (class mode `text`)

`ovd/2` splits one model into a **backbone** engine that runs once per image, a **head** engine that runs once per (image, class) pair, and a **text encoder** engine that runs when the classes change. A model whose image features do not depend on the classes (late fusion, like SAM3) can use it: the cost is paid per class in use instead of per class slot, and a class change needs no engine reload.

```json
{
  "contract": "ovd/2",
  "model": "sam3",
  "input": {"name": "pixel_values", "size": 420, "color": "RGB", "resize": "stretch", "mean": 127.5, "scale": 0.00784313725490196},
  "backbone": {"engine": "vit.engine", "max_batch": 4, "outputs": ["fpn0", "fpn1", "fpn2"]},
  "head": {
    "engine": "head.engine",
    "max_rows": 8,
    "inputs": {"fpn0": "fpn0", "fpn1": "fpn1", "fpn2": "fpn2"},
    "classes": {"features": "text_features", "mask": "text_mask"},
    "outputs": {"detections": "detections", "masks": "masks"}
  },
  "classes": {"mode": "text", "max_len": 32, "dim": 256, "text_encoder": {"engine": "text_encoder.engine", "tokenizer": "facebook/sam3",
              "inputs": {"ids": "input_ids", "mask": "attention_mask"}, "outputs": {"features": "text_features", "mask": "text_mask"}}},
  "source": {"exporter": "SAM3-Edge export.py", "mode": "text", "checkpoint": "facebook/sam3", "fix": true, "prune": []}
}
```

| Field | Meaning |
|---|---|
| `input` | the image input of the backbone engine, as in `ovd/1`: `[B,3,height,width]`, `width`, `height` (and `size` when square), `color`, `resize`, `mean`, `scale` |
| `backbone.engine`, `max_batch` | the engine that takes `input` and runs once per image; its dynamic batch is 1..`max_batch` (cameras per `nvinfer`) |
| `backbone.outputs` | the backbone's output tensor names; dtype and shape are those of the engine's bindings (fp16 `[B,C,H,W]` for SAM3) |
| `head.inputs` | map head input tensor name -> backbone output name that feeds it; every entry is fed with the backbone feature of the row's image |
| `head.classes.features`, `mask` | head inputs that carry the row's class: `features` fp16 `[rows,max_len,dim]`, `mask` bool `[rows,max_len]` |
| `head.max_rows` | largest dynamic rows axis (axis 0 of every head input and output), a profile of 1..`max_rows`; it bounds the classes summed over the cameras of one batch and sets the head's memory |
| `head.outputs.detections` | `[rows,Q,6]` fp16 or fp32 = `x1 y1 x2 y2 score class`: pixels of the width x height input, clamped to it; Q is the engine's query count (axis 1); the engine writes 0 in `class` (the host sets it) |
| `head.outputs.masks` | optional `[rows,Q,h,w]` fp16 or fp32 probabilities in [0,1] over the whole input image; row r and query q belong to detections `[r,q]` |
| `classes.mode` | `text` |
| `classes.max_len`, `dim` | tokens per class, feature size |
| `classes.text_encoder` | `engine` (relative to the folder; dynamic batch of at least `backbone.max_batch`), `tokenizer` (a Hugging Face tokenizer: repo id from the local cache or a local folder with `tokenizer.json`; padded and truncated to `max_len`), `inputs.ids`/`inputs.mask` int64 `[B,max_len]`, `outputs.features` fp16 `[B,max_len,dim]` / `outputs.mask` bool `[B,max_len]` |
| `source` | how the engine was made; informational |

**Rows.** The host builds a list of rows for each inference; row r is a pair (image b_r, class c_r), where b_r indexes the backbone batch and c_r the class list. For every head input it puts the backbone output of image b_r at row r (repeated per row; the head never sees a batch of images) and the encoded class c_r in the class inputs. Rows are independent: any subset and order of pairs is valid, up to `max_rows`, so each camera pays only for its own classes. A row whose `mask` is all false scores 0.

**Class column.** The head cannot know the class list, so the host sets the `class` column to c_r after the head runs; the row number is the only link between a detection and its (image, class) pair, so the host keeps its row list until the output is parsed. Score threshold, NMS (within a row) and mask resampling work as in `ovd/1` with the class replaced by the row.

## How it works

**baked.** The engine takes only an image and runs in `nvinfer` like any detector. Cameras with different classes share one engine: `run_baked.py` takes the union of every camera's classes and picks, under the `engines` folder, the engine whose manifest `labels` contain all of them (the one with the fewest labels; `size` and `model` narrow the choice). Each camera then keeps only its own classes. When the config changes, it picks again: the same engine updates only the per-camera filter; another one is swapped in through `nvinfer`'s `config-file-path` without a restart; if none has the classes, it logs an error and keeps the current engine and classes. It never builds an engine: export the class sets you need beforehand.

```
run_baked.py
  N x nvurisrcbin -> nvstreammux -> nvinfer (interval) -> nvtracker
    -> PerCameraFilter (each camera's own classes) -> tiler -> nvdsosd -> nvv4l2h264enc -> mp4
```

**text.** The classes are runtime inputs and the model runs as three engines. `nvinfer` runs the backbone (`vit.engine`, image to feature maps) for the whole batch, with `disable-output-host-copy` and a stub parser (`parser/ovd_none.cpp`, no objects: `nvinfer` only marks a frame as inferred, which `nvtracker` needs, for detector-type networks). A probe on `nvinfer`'s output reads the feature maps as GPU tensors from the tensor meta (`frame_meta.tensor_items`, `torch.from_dlpack`), copies each frame's features once per class of that camera into the head's row buffer (device to device), and runs the head engine (`head.py`) on all rows of the batch, with one CUDA graph per row count. It keeps the detections above the score threshold, runs NMS per row and attaches object and mask meta (`class_id` = generation tag + the class's position in its camera's list). Only the classes in use cost anything, and each camera has its own. A class change in the config: `text_encoder.py` encodes the classes it has not seen (it loads the 711 MB text encoder engine for that and frees it again unless `keep_text_encoder = true`), the new features are swapped in between two batches, and the labels switch with the detections that come from them: the generation number rides in `class_id`, so a detection is always named from the classes it was computed with. No `nvinfer` reload, no stall. `nvtracker` and the per-camera labeller follow, as in `baked`.

```
run_text.py
  N x nvurisrcbin -> nvstreammux -> nvinfer (backbone, stub parser) -> head probe (head.engine on rows, detections + masks)
    -> nvtracker -> PromptLabeler (keeps and labels each camera's own classes) -> tiler -> nvdsosd -> nvv4l2h264enc -> mp4
```

**External text** (prototype, `run_external.py`, `configs/external.txt`: `engine`, `text`, `classes`, optional `plugin` to override the one in the engine folder). A `baked` engine whose K class slots are filled at runtime by the exporter's TensorRT plugin (manifest `classes.external`, labels `slot0..`): the app loads the plugin `.so` from the engine folder before `nvinfer` reads the engine, encodes the classes with the `text` engine folder's text encoder and calls the plugin's `set` on every config change. The engine writes the generation of the features it read into `class` (`generation`), and the app keeps the labels and camera filter of each generation, so a detection is named from the classes it was computed with, as in `run_text.py`. Stock `nvinfer`, baked speed (2 cameras, interval 0: 13.6 vs 13.8 fps), classes seen before switch in about 0.5 s, new ones in about 8 s, no stall.

Both write their `nvinfer` config to `output/nvinfer/` from the manifest. For `baked` the parser (`OvdParseBoxesMasks`, or `OvdParseBoxes` for an engine without masks) keeps detections over the score threshold, runs NMS within each class, and resamples each mask bilinearly over its box; `run_text.py` does the same in `head.py`.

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

[cam0]
prompt = forklift, person

[cam1]
prompt = spilled liquid on the floor

[model]
engine = /path/to/engines/sam3_672_text
conf = 0.3
masks = true
cuda_graph = true
keep_text_encoder = false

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
| `conf` | score threshold |
| `masks` | default `true`: draw instance masks (`false` is faster; baked: the parser skips them) |
| `cuda_graph` | text, default `true`: one CUDA graph per row count for the head |
| `keep_text_encoder` | text, default `false`: keep the text encoder engine (711 MB) loaded; `false` loads it only when a new class appears |
| `classes` / `prompt` | comma-separated class names; under `[model]` the fallback (baked), under `[camN]` that camera's; text: an empty prompt is prompt-free, one learned `object` slot (`prompts/object.pt`) that finds objects of any class |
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
├── run_text.py       # pipeline for class mode text
├── run_external.py   # prototype: baked engine with external text (plugin), live classes in stock nvinfer
├── engines.py        # reads manifest.json (ovd/1, ovd/2), picks baked engines, writes the nvinfer configs
├── head.py           # text: TensorRT wrapper, the head engine with CUDA graphs, NMS, mask resampling
├── text_encoder.py   # text: Hugging Face tokenizer + text-encoder engine, loaded on demand
├── colors.py         # box and mask colour per object: hue from the class, shade from the track
├── configs/          # baked.txt, text.txt, tracker.yml (NvSORT)
├── parser/           # ovd_parser.cpp (baked parser), ovd_none.cpp (text: stub parser), test_parser.cpp, stub/ (header stand-in for the test)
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
