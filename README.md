# deepstream-ovd

Multi-camera DeepStream pipelines for open-vocabulary detection and segmentation models (SAM3, Grounding DINO, ...) exported to one engine contract.

An exporter writes TensorRT engines plus a `manifest.json` that follows the engine contract `ovd/1` below (this README is its canonical definition). The pipelines here read only that manifest: they do not know which model built the engine. They read RTSP or `file://` sources, run one shared `nvinfer` + NvSORT tracker, draw boxes and instance masks, and write an annotated H264 mp4 to `output/`. Both reload the classes while running when you edit their config file.

Exporters: SAM3-Edge (https://github.com/tuan2k33/SAM3-Edge).

**Tested on:** DeepStream 9.2 + pyservicemaker, TensorRT 11.5, Python 3.14, CUDA 13, one environment (RTX 3050 Ti 4 GB, WSL2), with SAM3 engines, on file sources and on fake RTSP sources (`rtspt://`). DeepStream 9.2 is released for TensorRT 10.16 + Python 3.12: `setup/trt11.sh` rebuilds the parts that depend on those versions (no sudo).

| | `run_baked.py` | `run_text.py` |
|---|---|---|
| Engine | class mode `baked`: classes fixed in the engine, one engine per class set | class mode `text`: classes are runtime inputs, one engine pair for any classes |
| Config | `configs/baked.txt` | `configs/text.txt` |
| Changing the classes | moves to another engine that already exists under `engines`, or only updates the per-camera filter if the current engine has them; never builds one | the text encoder re-encodes the new classes and the next batch uses them, no engine reload and no stall (needs the patched `nvinfer` that `setup/trt11.sh` builds) |
| Limits | cost grows with the number of classes in the engine | up to `k_max` different classes over all cameras, up to `max_batch` cameras |

## Quick start

```bash
bash setup/trt11.sh          # once: DeepStream 9.2 for TensorRT 11 + this Python in ~/.dev/deepstream, and the parser parser/libovd_parser.so
source setup/env.sh          # in every shell that runs a pipeline
.venv/bin/python run_baked.py          # or run_text.py; edit configs/baked.txt or configs/text.txt first
```

Python needs `tensorrt`, `numpy`, `cuda-python`, `pyyaml` and `tokenizers` + `huggingface_hub` (for `run_text.py`); `pyservicemaker` comes from DeepStream (`setup/env.sh` puts the build of `setup/trt11.sh` on `PYTHONPATH`). Also needed: `ffmpeg`.

`setup/trt11.sh` rebuilds DeepStream's `nvinfer` libraries and `pyservicemaker` only if they are not built yet (`OVD_REBUILD=1` forces it; one built before the live text-update patch is reported as outdated and needs that rebuild); it always rebuilds the parser. `OVD_DS_HOME` moves the DeepStream folder from `~/.dev/deepstream`. In short: `nvinfer` and its logger are recompiled against TensorRT 11 (the build-an-engine code TensorRT 11 removed is skipped), the closed tracker is pointed at TensorRT 11 with a symlink, NVIDIA's `libnvv4l2.so` stands in for the system `libv4l2` without root, and the `pyservicemaker` binding is patched for pybind11 on Python 3.14.

**A stock DeepStream install** (`/opt/nvidia/deepstream/deepstream`, its own TensorRT 10 and Python 3.12) also works: build the engines on that machine (an engine only loads in the TensorRT version that built it) and build the parser yourself:

```bash
g++ -shared -fPIC -O2 -std=c++17 -o parser/libovd_parser.so parser/ovd_parser.cpp \
    -I/opt/nvidia/deepstream/deepstream/includes -I/usr/local/cuda/include
```

All `gpu-id` properties stay `0`; pick the GPU with `CUDA_VISIBLE_DEVICES=N`. On WSL2 set `DS_NVBUF_MEMTYPE=1` (`setup/env.sh` does). `DS_CONFIG` overrides the config file.

## Engine contract `ovd/1`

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
| `input` | the image input: tensor `name`, fp32 `[B,3,size,size]` (square), `color` `RGB` (or `BGR`), `resize` `stretch` (plain resize to size x size, no letterbox), value fed = `(pixel - mean) * scale` on 0-255 pixels |
| `outputs.detections` | `[B,N,6]` fp16 or fp32 = `x1 y1 x2 y2 score class`, in pixels of the size x size input, clamped to it; `class` is the class slot (index into `labels`, or the text slot) |
| `outputs.masks` | optional, `[B,N,h,w]` fp16 or fp32 probabilities in [0,1]; row i belongs to detection row i and covers the whole input image (not the box) |
| `max_batch` | largest batch of the engine's profile (cameras per `nvinfer`) |
| `classes.mode` | `baked` or `text` |
| `classes.labels` | `baked`: the class names, in slot order |
| `classes.k_max`, `max_len`, `dim` | `text`: class slots per image, tokens per class, feature size |
| `classes.inputs` | `text`: the engine's extra inputs `features` fp16 `[B,k_max,max_len,dim]` and `mask` bool `[B,k_max,max_len]` (a slot with an all-false mask is unused and scores 0) |
| `classes.text_encoder` | `text`: `engine` (relative to the folder), `tokenizer` (a Hugging Face tokenizer: repo id from the local cache or a local folder with `tokenizer.json`; padded and truncated to `max_len`), `inputs.ids`/`inputs.mask` int64 `[B,max_len]`, `outputs.features` fp16 `[B,max_len,dim]` / `outputs.mask` bool `[B,max_len]` |
| `source` | how the engine was made; informational |

## Engine contract `ovd/2` (DRAFT)

Draft, not implemented by any pipeline yet. `ovd/1` stays as it is for single-engine folders; `ovd/2` splits one model into a **backbone** engine that runs once per image and a **head** engine that runs once per (image, class) pair. A model whose image features do not depend on the classes (late fusion) can use it: the cost is paid per class in use instead of per class slot, and a class change needs no input patching of the backbone engine.

```json
{
  "contract": "ovd/2",
  "model": "sam3",
  "input": {"name": "pixel_values", "size": 420, "color": "RGB", "resize": "stretch", "mean": 127.5, "scale": 0.00784313725490196},
  "backbone": {"engine": "vit.engine", "max_batch": 4, "outputs": ["fpn0", "fpn1", "fpn2"]},
  "head": {
    "engine": "head.engine",
    "max_rows": 20,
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
| `input` | as in `ovd/1`: the image input of the backbone engine |
| `backbone.engine`, `max_batch` | the engine that takes `input` and runs once per image; its dynamic batch is 1..`max_batch` |
| `backbone.outputs` | the backbone's output tensor names, in the order the head list them; the dtype and shape are those of the engine's bindings (fp16 `[B,C,H,W]` for SAM3) |
| `head.inputs` | map head input tensor name -> backbone output name that feeds it. Every entry is fed with the backbone feature of the row's image |
| `head.classes.features`, `mask` | `text`: head inputs that carry the row's class: `features` fp16 `[rows,max_len,dim]`, `mask` bool `[rows,max_len]` (an all-false mask marks an unused row: it scores 0). For `baked`: absent, the class is part of the head and the rows are images x `labels` in label order (open point: a `baked` head still needs a way to pick the label per row) |
| `head.max_rows` | largest dynamic rows axis (axis 0 of every head input and output), a profile of 1..`max_rows` |
| `head.outputs.detections` | `[rows,Q,6]` fp16 or fp32 = `x1 y1 x2 y2 score class`; box and score as in `ovd/1` (pixels of the size x size input, clamped); Q is the engine's query count (axis 1) |
| `head.outputs.masks` | optional `[rows,Q,h,w]`, as in `ovd/1`, row r and query q belong to detections `[r,q]` |
| `classes` | as in `ovd/1` minus `k_max` and `inputs` (the number of classes is bounded by `head.max_rows` only): `text` has `max_len`, `dim`, `text_encoder`; `baked` has `labels` |

**Rows.** A host builds a list of rows; row r is a pair (image b_r, class c_r), where b_r indexes the backbone batch of the current inference and c_r the class list (`labels`, or the encoded texts). For every head input the host puts the backbone output of image b_r at row r (the features are repeated or gathered per row; the head never sees a batch of images), and the class inputs of c_r at row r. Rows of one inference are independent: any subset and order of pairs is valid, up to `max_rows`, so each camera pays only for its own classes.

**Class column.** The head cannot know the class list, so the `class` column of `detections` is not meaningful (engines write 0). The host sets it to c_r, the index of the row's class in the class list, after the head runs; a detection's image is b_r. The row number r is the only link between a detection and its (image, class) pair, so a host keeps its row list until the output is parsed. Everything else (score threshold, NMS within a row, mask resampling) works as in `ovd/1` with the class slot replaced by the row.

## How it works

**baked.** The engine takes only an image and runs in `nvinfer` like any detector. Cameras with different classes share one engine: `run_baked.py` takes the union of every camera's classes and picks, under the `engines` folder, the engine whose manifest `labels` contain all of them (the one with the fewest labels; `size` and `model` narrow the choice). Each camera then keeps only its own classes. When the config changes, it picks again: the same engine updates only the per-camera filter; another one is swapped in through `nvinfer`'s `config-file-path` without a restart; if none has the classes, it logs an error and keeps the current engine and classes. It never builds an engine: export the class sets you need beforehand.

```
run_baked.py
  N x nvurisrcbin -> nvstreammux -> nvinfer (interval) -> nvtracker
    -> PerCameraFilter (each camera's own classes) -> tiler -> nvdsosd -> nvv4l2h264enc -> mp4
```

**text.** The classes are runtime inputs: `text_encoder.py` runs the manifest's text-encoder engine with its tokenizer from Python, and the parser library copies the features into the image engine's extra inputs when `nvinfer` loads its context. Every frame is scored against the union of all cameras' classes (at most `k_max`) and each camera keeps its own. A change writes a new numbered snapshot; the patched `nvinfer` (`setup/patch_nvdsinfer_inputs.py`) asks the parser before every batch whether there is one and copies it into the engine's input buffers on its inference stream, so batches already queued keep the old classes and later ones get the new. The parser tags each detection's class id with the snapshot number, which is how the labels switch exactly when the detections come from the new features. The engine is never reloaded. `run_text.py` refuses to start with an `nvinfer` built without the patch; rebuild it once with `OVD_REBUILD=1 bash setup/trt11.sh`.

```
run_text.py
  text_encoder.py encodes the classes, writes them to /dev/shm/ovd_<pid>_*
  N x nvurisrcbin -> nvstreammux -> nvinfer (text features injected by parser/ovd_parser.cpp) -> nvtracker
    -> PromptLabeler (keeps and labels each camera's own classes) -> tiler -> nvdsosd -> nvv4l2h264enc -> mp4
```

Both write their `nvinfer` config to `output/nvinfer/<engine folder>.txt` from the manifest. The parser (`OvdParseBoxesMasks`, or `OvdParseBoxes` for an engine without masks) keeps detections over the score threshold, runs NMS within each class slot, and resamples each mask bilinearly over its box.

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
engine = /path/to/engines/sam3_420_text
conf = 0.3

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
| `model`, `size` | baked, optional: only engines with this manifest `model` / input size |
| `engine` | text: the engine folder, relative to the config file |
| `conf` | score threshold |
| `classes` / `prompt` | comma-separated class names; under `[model]` the fallback (baked), under `[camN]` that camera's |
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
├── engines.py        # reads manifest.json, picks baked engines, writes the nvinfer config
├── text_encoder.py   # text-encoder engine + Hugging Face tokenizer, writes the class features for the parser
├── configs/          # baked.txt, text.txt, tracker.yml (NvSORT)
├── parser/           # ovd_parser.cpp (nvinfer parser + input-layer loader), test_parser.cpp, stub/ (header stand-in for the test)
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
