@README.md

# CLAUDE.md

Docs, all English: `README.md` (users), this file (agent rules and traps), `SPRINT.md` (state and plan). Do not add more Markdown files.

## Environment

- `.venv` (Python 3.14, `mkproj`) is layered on the shared `~/.dev/venv` through `_base_env.pth`: `tensorrt`, `numpy`, `cuda-python`, `tokenizers`, `huggingface_hub`, `pyyaml` come from there; nothing is installed in `.venv` itself. `pyservicemaker` is the build in `~/.dev/deepstream/build/pysm`, put on `PYTHONPATH` by `setup/env.sh` (a `.pth` in `.venv` was blocked by the guard). Run pipelines with `source setup/env.sh && .venv/bin/python run_*.py` from the repo root. Exception: `test/rtsp_serve.py` runs on `/usr/bin/python3`.
- DeepStream 9.2 is shared in `~/.dev/deepstream` (`OVD_DS_HOME`), already rebuilt for TensorRT 11. `setup/trt11.sh` skips that part when it is built; do not force it (`OVD_REBUILD=1`) without the user: the stock rebuilt `nvinfer` is all `text` needs. The only things to rebuild after a parser change are `parser/libovd_parser.so` and `parser/libovd_none.so` (the two `g++` lines at the end of `setup/trt11.sh`).
- Test engines come from the exporter SAM3-Edge (`../SAM3-Edge/weight/`: `sam3_672_baked_person`, `sam3_672_baked_car_truck`, `sam3_672_baked_object` (prompt-free), `sam3_672_text`, `sam3_672_baked_external4` (with its plugin), `sam3_1344x672_baked_person` (non-square), each with `manifest.json`). Never export or rebuild engines from this repo; that is the exporter's job. An engine only loads in the TensorRT version that built it.
- `data` is the shared `~/.dev/data` (only add files). Test videos are built into `output/video/` (COCO val2017 images with people and cars, `ffmpeg`), not into `data/`.

## Rules

- **Only the contract.** Pipelines read `manifest.json` (`engines.load`) and nothing model-specific: no import of an exporter, no model names in code. This README is the canonical `ovd/1` and `ovd/2`; `ovd/2` (README) is the contract of class mode `text`; class modes are `baked` and `text` only. A contract change bumps `ovd/N` and goes into README first.
- **No auto-build.** `run_baked.py` uses only engines that exist; with no engine for the union of classes it logs an error and keeps the current engine and filter. Live class changes without a new engine are only for class mode `text`.
- FP16 engines (`network-mode=2` is ignored for a prebuilt engine, kept for clarity). No FP32 runs.
- **`text` = `ovd/2`, split.** `nvinfer` runs only `vit.engine` (network-type 0, `parser/ovd_none.cpp` returns no objects: `nvinfer` sets `bInferDone` only for detector, classifier and segmentation networks and `nvtracker` needs it; `output-tensor-meta`, `disable-output-host-copy`), the head runs in the Python probe `HeadProbe` (`head.py`). Do not patch `nvinfer`'s input layers or reload the context for a text change (a reload stalls 11-15 s).
- **Probe traps.** Frame meta wrappers are invalid after the iterator advances: collect what you need from one `frame_items` pass, then attach objects in a second pass. The tensor metas' GPU tensors (`torch.from_dlpack`) are only valid inside the probe: copy device to device into the row buffer there. `nvinfer`'s output pool grows while tensor metas are held (a bufferpool resize failure showed only with interval 0 and no tracker). A Python exception in a probe aborts the process: `handle_metadata` wraps and prints it. `mask_params.mask_array` needs a `malloc`'d buffer (libc, never freed by Python: the meta pool frees it), numpy-owned memory crashes. The head's CUDA graph is captured once per row count with fixed buffers: the staging and output buffers must keep their addresses.
- **Generation tag.** `class_id = gen % GEN_MOD * CLASS_STRIDE + slot` (`GEN_MOD` 8, `CLASS_STRIDE` 16: at most 16 classes per camera, also checked against `head.max_rows` over all cameras on every config change; an invalid change is logged and ignored). `State` keeps one prompt dict per `gen % 8`; `PromptLabeler` decodes the tag, so a label changes only on detections computed with the new features. Rows are laid out per frame in the probe from the snapshot taken at the start of the batch.
- **Text encoder on demand.** `TextEncoder` loads `text_encoder.engine` (711 MB) only when a class is not in its cache and frees it afterwards (`keep_text_encoder = true` keeps it). The head's context memory is about 48 MiB per `head.max_rows` row (`tools/bench_head.py` in SAM3-Edge): the cap of the whole text mode on a 4 GB GPU.
- Input size: read it with `engines.input_wh` (manifest `width`/`height`, or the older square `size`); `infer-dims` is `3;H;W`. Never assume square.
- `nvstreammux` does not keep camera b in batch row b: the probe takes the camera of each frame from `frame_meta.pad_index`, never from the batch position.
- Masks need `output-instance-mask=1` in the nvinfer config (without it no mask is attached and nothing is drawn) and a parser mask of at least 2 x 2 (`nvdsosd` fails with NPP `-57`, `NPP_RECTANGLE_ERROR`, on a 1-pixel side and then draws no mask). Masks appear on inferred frames only; tracker-filled frames carry none. The per-camera filters hide an object by clearing box and label and setting `mask_params.threshold` above 1 (nothing drawn): pyservicemaker cannot remove an object, and nulling `mask_params.data` would leak it (the meta pool frees it only when `data` and `size` are set).
- After a class change, tracks from before it keep their old class number (and label) for a few seconds: accepted by the user, do not add code for it.
- **External text** (`run_external.py`): the engine's class column is `gen * stride + slot` (manifest `classes.external.generation`); `FrameLog` keeps labels and camera filter per generation (`set_generation`) and decodes in `resolve`, the `nvinfer` config gets `mod * stride` classes. The plugin `.so` comes from the engine folder (`classes.external.plugin`); `plugin` in the config only overrides it. Engines without `generation` are refused (re-export). The encoder output is synced on the app's own stream, never the whole device. Check: `output/exttest/` style runs, a class change every 0.4 s that reorders slots, per-camera labels against a run without changes.
- The text encoder must stay bit-identical to SAM3's `Sam3Processor` + `text_encoder.engine` for SAM3 engines (checked 2026-12-20 on 7 prompts x many runs: same tokens, same fp16 features). `tokenizers` truncates to `max_len`.

## DeepStream 9.2 on TensorRT 11 + Python 3.14: why `setup/` looks like this

The requirement was one environment, no sudo, no second TensorRT or Python. DeepStream 9.2 is released for Ubuntu 24.04, TensorRT 10.16, CUDA 13.2, Python 3.12; the dev machine has Ubuntu 26.04, GStreamer 1.28, TensorRT 11.5, CUDA 13.5, Python 3.14. Only a few files depend on the versions (found with `ldd` and `nm -D --undefined-only`):

- `libnvds_infer.so` (the core of `nvinfer`) and `libnvds_inferlogger.so` use TensorRT's C++ objects, whose layout changed between 10 and 11: recompiled from the SDK sources (`sources/libs/`). The stock libraries stay next to the new ones as `*.trt10`.
- The closed tracker `libnvds_nvmultiobjecttracker.so` only imports three C entry points (`createInferBuilder_INTERNAL`, `createInferRuntime_INTERNAL`, `createNvOnnxParser_INTERNAL`) that TensorRT 11 still has, and NvSORT never calls them: the symlinks `libnvinfer*.so.10 -> .so.11` in `shim/` are enough.
- No `install.sh` (needs root): its main job is replacing the system `libv4l2.so.0` with NVIDIA's `libnvv4l2.so`, which the `nvv4l2` decoder and encoder go through (without it: `libv4l2: error getting capabilities: Inappropriate ioctl for device`). The `shim/` symlink at the front of `LD_LIBRARY_PATH` plus `LIBV4L2_PLUGIN_DIR` (found with `strings libnvv4l2.so`) does it. GStreamer 1.28 and CUDA 13.x need nothing.
- `patch_nvdsinfer.py` wraps 14 blocks of the build-an-engine-from-a-model path (`IInt8Calibrator`, `BuilderFlag::kFP16/kINT8`, `platformHasFastFp16`, `ITensor::setType`, `ILayer::setPrecision`, `kEXPLICIT_BATCH`, about 30 compile errors) in `#if NV_TENSORRT_MAJOR < 11`: TensorRT 11 removed them because precision lives in the model. Loading a prebuilt engine is untouched.
- Segfault when `nvinfer` starts, if only `libnvds_infer.so` is rebuilt: `initLibNvInferPlugins` made a virtual call on `gTrtLogger`, an object with the wrong layout because `libnvds_inferlogger.so` was still the TensorRT 10 build. Rebuild both. A SIGSEGV handler printed nothing (the crash was in a GStreamer thread); `apt-get download gdb` + `dpkg -x` gives a debugger without root.
- `pyservicemaker` for Python 3.14: pybind11 2 does not support 3.14, pybind11 3 refuses `keep_alive` on `def_property_readonly`. `patch_pyservicemaker.py` turns the three getters into `py::cpp_function`; one `g++` command builds the binding. `pyservicemaker` imports `yaml`, hence pyyaml.
- Plugins that do not load here for lack of system libraries and are not used: `nvmultiurisrcbin`, `nvinferserver`, `nvdslogger`, `ucx`.

Traps:

- Run a change of an engine's I/O types through the real consumer: an fp16 `pixel_values` gives the right boxes in Python and no detections in `nvinfer` (it only writes float32 images; the log says `INPUT kHALF pixel_values`). Engines keep an fp32 image input.
- Log exceptions in watcher threads, never swallow them: a swallowed `ValueError` silently stops a hot-swap watcher.
- Over `rtsp://` (UDP) the fake cameras drop packets on loopback and the picture breaks up; use `rtspt://`.

## Pipeline gotchas

Measured on an RTX 50-series, driver 610.x, DeepStream 9.1; rechecked on RTX 3050 Ti / DeepStream 9.2 (2026-12-20). Keep them.

- **Encoder**: `nvv4l2h264enc`, with a `capsfilter` `video/x-raw(memory:NVMM),format=NV12` immediately before it. Without the explicit format GStreamer negotiates I420 (first in the sink template), the encoder misreads chroma and corrupts the image while the bitstream stays valid (`ffmpeg -v error` reports nothing: only looking at frames catches it). Set `idrinterval` explicitly; `iframeinterval` alone is ignored and leaves too few seek points. `nvh264enc` and `nvcudah264enc` do not work with a DeepStream hardware-decode source on this GPU/driver.
- **nvdsosd** `process-mode=1` (GPU); CPU mode costs ~9% fps with masks.
- **Colours**: `nvinfer` colours masked objects from an RNG reseeded per batch, in detection order, so colours jump when the order changes; both pipelines set `rect_params.border_color` after the tracker from `colors.object_color(class name, track id)` (hue from the class name, shade from the track id). The mask is drawn in the border colour.
- **Tracker**: NvSORT is cheaper than NvDCF and tolerates a high `interval`, but its stock `probationAge`/`minTrackerConfidence` assume detection on nearly every frame; at `interval=5` they must be lowered (`probationAge=1`, `minTrackerConfidence` about 0.1, see `configs/tracker.yml`) or tracks never mature and no boxes come out.
- **Labels**: frames the tracker fills between inferences carry confidence <= 0, so the probes keep the last detection score per track id (otherwise the label flips between `car 0.86` and `car`). Hiding another camera's object also needs `set_bg_clr = 0`: clearing the text leaves its black background box. The per-camera filter sits after the tracker so boxes carry through skipped frames.
- **Sources and output**: set `live-source` only when some source is not a file (live-stamping files stretches the output and the ffmpeg re-encode drops frames). `DS_NVBUF_MEMTYPE=1` (pinned buffers) is for WSL2, where `nvv4l2decoder` -> `nvstreammux` fails to link with device buffers; leave it unset on Jetson or bare metal. A run killed without EOS leaves an mp4 without `moov`.
- **Scaling filter**: `nvinfer` defaults `scaling-filter` to `NvBufSurfTransformInter_Default` (6, GPU-nearest; 0 nearest, 1 bilinear), so a 1280x720 frame is nearest-sampled into 420x420 or 960x960; the generated configs set `scaling-filter=1` (bilinear). SAM3 baked person, 2 cams, interval 0, 2240 frames (2026-12-21): 25656 vs 23976 detections at 0.4 (mean score 0.629 vs 0.630), 155.0 s vs 154.6 s, offline cv2 on 24 frames 195/198/197 (nearest/bilinear/area): SAM3 hardly cares; OWLv2 960 lost AR@100 0.593 -> 0.474 offline with nearest-like resizing.
- **One source never delivers frames** (no `  camN` lines for it, the run hangs after `Posted EOS` and the mp4 has no `moov`): the GPU is out of memory. Seen twice with a SAM3 672 baked engine built with `max_batch` 16 (2.5 GB context); the same run with the `max_batch` 4 build finishes with both sources. Use engines built for the camera count; `timeout -k` to stop such a run (it ignores SIGTERM).
- The parsers read the detection count and layer shapes from the output tensor at runtime, so they stay correct across baked class counts and camera counts without recompiling.

## Checks

No automated suite. From the repo root:
```bash
g++ -std=c++17 -I parser/stub parser/test_parser.cpp -o output/test_parser && output/test_parser   # baked parser, no DeepStream needed
source setup/env.sh && DS_CONFIG=output/<test config>.txt .venv/bin/python run_baked.py           # then run_text.py; edit the config while it runs
```
- `parser/stub/nvdsinfer_custom_impl.h` stands in for DeepStream's header only in the test; it lives in `stub/` so that the real build (`-I $DS/includes`) never picks it up.
- The pipelines are checked by running them on a local file (and fake RTSP, `rtspt://`), editing the config while running, and looking at frames of the output video (boxes, labels, masks on inferred frames). File sources run faster than real time: start config edits a few seconds after the first `  camN` log line, and use a long video (`ffmpeg -stream_loop`).
