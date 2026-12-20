# SPRINT (2026-12-20)

## Doing
- 2026-12-20: split from SAM3-Edge (history kept); pipelines read `manifest.json` (contract `ovd/1`), parser and text encoder are model-neutral, `run_baked.py` never builds an engine, masks are drawn.
- 2026-12-20: both pipelines checked over fake RTSP (2 cameras) on the rebuilt SAM3 engines: per-camera filtering, boxes, labels and masks right; `baked` class change applied at once; `text` change applied only after the engine reload (stream stalls). Parser test passes.
- 2026-12-20: code done for a `text` change without reload (`setup/patch_nvdsinfer_inputs.py` wired into `setup/trt11.sh`, `NvDsInferUpdateInputLayers` in the parser, generation tag in the class id, `run_text.py` refuses an unpatched `nvinfer`). Parser unit test passes and the patch compiles (`-fsyntax-only`). Not built, not run on GPU.

## Decisions for the user
- When to make the repo public.

## Next
- Rebuild `nvdsinfer` with `OVD_REBUILD=1 bash setup/trt11.sh` (needs the user's OK; shared `~/.dev/deepstream`), then test `run_text.py` on a file and on fake RTSP: edit `configs/text.txt` while running and time config edit -> first relabelled frame (expect well under 1 s, no stall; the old reload took 11-15 s). Check labels switch with the detections (no `cow` on people) and that two quick edits in a row both land.
- A second exporter on the contract (Grounding DINO, its own `<Model>-Edge` repo) to prove it is model-neutral. YOLOE dropped (AGPL-3.0).
- Real cameras; TensorRT 11.5 rebuild of `setup/trt11.sh` from scratch (the shared build was made against 11.4 headers and runs on 11.5).

## Stuck
