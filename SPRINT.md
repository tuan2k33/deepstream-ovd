# SPRINT (2026-12-21)

## Doing
- 2026-12-20: split from SAM3-Edge (history kept); pipelines read `manifest.json` (contract `ovd/1`), parser and text encoder are model-neutral, `run_baked.py` never builds an engine, masks are drawn.
- 2026-12-20: both pipelines checked over fake RTSP (2 cameras) on the rebuilt SAM3 engines: per-camera filtering, boxes, labels and masks right; `baked` class change applied at once; `text` change applied only after the engine reload (stream stalls). Parser test passes.
- 2026-12-21: `text` is the split contract `ovd/2` (backbone in `nvinfer`, head engine in a Python probe on GPU tensors, text encoder loaded on demand). The never-built `nvinfer` input patch (`patch_nvdsinfer_inputs.py`, `NvDsInferUpdateInputLayers`, snapshots, generation counting in the parser) is removed; commit `8216725` has it. Parser test passes; baked parser unchanged.

## Decisions for the user
- When to make the repo public.

## Next
- A C++ probe instead of the Python one is probably not worth it: the head (about 5.7 ms per row) dominates; revisit if the probe's host time shows in `[probe]` stats with many cameras.
- Keep the head's rows bounded: 4 cameras x 2 classes at `max_rows` 8; more needs a head built with a larger `max_rows` (about 48 MiB VRAM per row).
- A second exporter on the contract (Grounding DINO, its own `<Model>-Edge` repo) to prove it is model-neutral. YOLOE dropped (AGPL-3.0).
- Real cameras; TensorRT 11.5 rebuild of `setup/trt11.sh` from scratch (the shared build was made against 11.4 headers and runs on 11.5).

## Stuck
