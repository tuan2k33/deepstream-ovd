# CLAUDE.md

@README.md

Docs, all English: `README.md` (users), this file (agent rules), `SPRINT.md` (state and plan). Do not add more Markdown files. Why the DeepStream setup looks the way it does (TensorRT 11 patches, the segfault, pybind11): SAM3-Edge `research/NOTES.md` sections 3, 4 and 9.

## Environment

- `.venv` (Python 3.14, `mkproj`) is layered on the shared `~/.dev/venv` through `_base_env.pth`: `tensorrt`, `numpy`, `cuda-python`, `tokenizers`, `huggingface_hub`, `pyyaml` come from there; nothing is installed in `.venv` itself. `pyservicemaker` is the build in `~/.dev/deepstream/build/pysm`, put on `PYTHONPATH` by `setup/env.sh` (a `.pth` in `.venv` was blocked by the guard). Run pipelines with `source setup/env.sh && .venv/bin/python run_*.py` from the repo root. Exception: `test/rtsp_serve.py` runs on `/usr/bin/python3`.
- DeepStream 9.2 is shared in `~/.dev/deepstream` (`OVD_DS_HOME`), already rebuilt for TensorRT 11 (by SAM3-Edge's copy of the script). `setup/trt11.sh` skips that part when it is built; do not force it (`OVD_REBUILD=1`) without the user. The only thing to rebuild after a parser change is `parser/libovd_parser.so` (the `g++` line in `setup/trt11.sh`).
- Test engines: SAM3-Edge `weight/` (`sam3_420_baked_person`, `sam3_420_baked_car_truck`, `sam3_420_text`, each with `manifest.json`; renamed from `set-classes`/`open-text` on 2026-12-20). Never export or rebuild engines from this repo; that is the exporter's job. An engine only loads in the TensorRT version that built it.
- `data` is the shared `~/.dev/data` (only add files). Test videos are built into `output/video/` (COCO val2017 images with people and cars, `ffmpeg`), not into `data/`.

## Rules

- **Only the contract.** Pipelines read `manifest.json` (`engines.load`) and nothing model-specific: no import of an exporter, no model names in code. This README is the canonical `ovd/1` (SAM3-Edge's README only summarises it and links here); class modes are `baked` and `text` only (`none`/`postprocess` were dropped with SAM3-Edge's prompt-free, no consumer used them). A contract change bumps `ovd/N` and goes into README first.
- **No auto-build.** `run_baked.py` uses only engines that exist; with no engine for the union of classes it logs an error and keeps the current engine and filter. Live class changes without a new engine are only for class mode `text`. User decision of 2026-12-20.
- FP16 engines (`network-mode=2` is ignored for a prebuilt engine, kept for clarity). No FP32 runs.
- `NvDsInferInitializeInputLayers` is a fixed symbol `nvinfer` finds through `dlsym`; never rename it. It runs once per context (re)load, not per frame: a text change = write the snapshot, then `nvinfer.set({"config-file-path": <same path>})`. Snapshot files are `$OVD_SNAPSHOT_PREFIX<input layer name>.bin` + `meta.txt` (rows, slots); `run_text.py` sets the prefix to `/dev/shm/ovd_<pid>_` and deletes the files at the end.
- Every batch row gets the same text slots (the union of all cameras' classes): `nvstreammux` does not keep camera b in batch row b. The probes filter per camera afterwards.
- Masks need `output-instance-mask=1` in the nvinfer config (without it no mask is attached and nothing is drawn) and a parser mask of at least 2 x 2 (`nvdsosd` fails with NPP `-57`, `NPP_RECTANGLE_ERROR`, on a 1-pixel side and then draws no mask). Masks appear on inferred frames only; tracker-filled frames carry none. The per-camera filters hide an object by clearing box and label and setting `mask_params.threshold` above 1 (nothing drawn): pyservicemaker cannot remove an object, and nulling `mask_params.data` would leak it (the meta pool frees it only when `data` and `size` are set).
- After a class change, tracks from before it keep their old class number (and label) for a few seconds: accepted by the user, do not add code for it.
- The text encoder must stay bit-identical to SAM3's `Sam3Processor` + `text_encoder.engine` for SAM3 engines (checked 2026-12-20 on 7 prompts x many runs: same tokens, same fp16 features). `tokenizers` truncates to `max_len`; the old processor did not truncate (a > 32-token prompt crashed it).
- Pipeline gotchas (encoder caps `NV12` before `nvv4l2h264enc`, `idrinterval`, NvSORT `probationAge`/`minTrackerConfidence` at high `interval`, `live-source` only for non-file sources, `DS_NVBUF_MEMTYPE=1` on WSL2, `set_bg_clr = 0` to hide a label): SAM3-Edge `research/NOTES.md` section 9. Keep them.

## Checks

No automated suite. From the repo root:
```bash
g++ -std=c++17 -I parser/stub parser/test_parser.cpp -o output/test_parser && output/test_parser   # parser + snapshot loader, no DeepStream needed
source setup/env.sh && DS_CONFIG=output/<test config>.txt .venv/bin/python run_baked.py           # then run_text.py; edit the config while it runs
```
- `parser/stub/nvdsinfer_custom_impl.h` stands in for DeepStream's header only in the test; it lives in `stub/` so that the real build (`-I $DS/includes`) never picks it up.
- The pipelines are checked by running them on a local file (and fake RTSP, `rtspt://`), editing the config while running, and looking at frames of the output video (boxes, labels, masks on inferred frames). File sources run faster than real time: start config edits a few seconds after the first `  camN` log line, and use a long video (`ffmpeg -stream_loop`).
