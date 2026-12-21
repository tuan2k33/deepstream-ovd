# SPRINT (2026-12-21)

## Doing
- 2026-12-20: split from SAM3-Edge (history kept); pipelines read `manifest.json` (contract `ovd/1`), parser and text encoder are model-neutral, `run_baked.py` never builds an engine, masks are drawn.
- 2026-12-20: both pipelines checked over fake RTSP (2 cameras) on the rebuilt SAM3 engines: per-camera filtering, boxes, labels and masks right; `baked` class change applied at once; `text` change applied only after the engine reload (stream stalls). Parser test passes.
- 2026-12-21: `text` is the split contract `ovd/2` (backbone in `nvinfer`, head engine in a Python probe on GPU tensors, text encoder loaded on demand). The never-built `nvinfer` input patch (`patch_nvdsinfer_inputs.py`, `NvDsInferUpdateInputLayers`, snapshots, generation counting in the parser) is removed; commit `8216725` has it. Parser test passes; baked parser unchanged.
- 2026-12-21 checks (RTX 3050 Ti, 2 file cameras, interval 2, `nvdsosd` GPU): `run_text.py` 50.8 fps total with masks, 50.9 without (prototype 45 / 51, CPU osd); head probe about 55 ms per batch of 2 (wait for the head 46 ms, host work under 8 ms). Prompt edit, cached classes (car <-> person): first new label 0.5-0.6 s after the edit, no stall (max gap 0.36 s), no wrong label. New classes (bus, truck): first new label 6.6 s (text encoder load 6.2 s), old labels kept meanwhile, max gap 0.48 s, no wrong label. Over fake RTSP (`rtspt://`, 2 cameras): frames and labels right, but only about 9 fps total with long gaps: same as the prototype, the fake RTSP source, not the pipeline. `run_baked.py` re-tested on a file after the parser rebuild: boxes and labels right. Parser test passes.
- 2026-12-21: `scaling-filter` (nvinfer default 6 = GPU-nearest) now `1` (bilinear) in both generated configs. SAM3 baked person: same fps (155.0 s nearest vs 154.6 s bilinear for 2240 frames at interval 0), detections at 0.4 25656 -> 23976 (mean score unchanged, offline cv2 shows no difference). OWLv2 960 objectness through `run_baked.py` (2 file cams, interval 2): 2240 frames in 49.7 s (about 45 fps total), conf 0.1 gives 4.8 boxes per inferred frame (whole objects and parts, many small), conf 0.2 5.2 (misses large objects such as a cow); no contract problem. Logs in `output/scaling/`.

- 2026-12-21: an empty `text` prompt is prompt-free (`prompts/object.pt`, label `object`; the word `object` stays a normal prompt); code only, not run yet. `run_external.py` prototype: baked engine with the SAM3-Edge text plugin in stock `nvinfer` (numbers in README).

## Decisions for the user
- When to make the repo public.

## Next
- A C++ probe instead of the Python one is probably not worth it: the head (about 5.7 ms per row) dominates; revisit if the probe's host time shows in `[probe]` stats with many cameras.
- Keep the head's rows bounded: 4 cameras x 2 classes at `max_rows` 8; more needs a head built with a larger `max_rows` (about 48 MiB VRAM per row).
- A second exporter on the contract (Grounding DINO, its own `<Model>-Edge` repo) to prove it is model-neutral. YOLOE dropped (AGPL-3.0).
- Real cameras; TensorRT 11.5 rebuild of `setup/trt11.sh` from scratch (the shared build was made against 11.4 headers and runs on 11.5).
- `run_external.py`: generation tag for in-flight frames, sync only the encoder stream (the 0.3 s switch is a device-wide sync); run `run_text.py` once with an empty prompt.

## Stuck
