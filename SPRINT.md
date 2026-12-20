# SPRINT (2026-12-20)

## Doing
- 2026-12-20: split from SAM3-Edge (history kept); pipelines read `manifest.json` (contract `ovd/1`), parser and text encoder are model-neutral, `run_baked.py` never builds an engine, masks are drawn.
- 2026-12-20: both pipelines checked over fake RTSP (2 cameras) on the rebuilt SAM3 engines: per-camera filtering, boxes, labels and masks right; `baked` class change applied at once; `text` change applied only after the engine reload (stream stalls). Parser test passes.
- Work in progress, uncommitted: no reload on a `text` change. `setup/patch_nvdsinfer_inputs.py` lets the parser refresh the text inputs before each batch (`NvDsInferUpdateInputLayers`), with a generation number in the class id (`CLASS_STRIDE`, `GEN_MOD` in `run_text.py`) so labels follow the features. Touches `parser/ovd_parser.cpp`, `parser/test_parser.cpp`, `text_encoder.py`, `run_text.py`; not yet built into `setup/trt11.sh` or tested over RTSP.

## Decisions for the user
- When to make the repo public.

## Next
- Live `text` change over RTSP: `set()` returns in 0.02 s but `nvinfer` reloads the 968 MB engine 11-15 s later while the stream stalls, and until then the new labels sit on the old features (people labelled `cow`). Fix in progress (see Doing): update the inputs without a reload.
- A second exporter on the contract (Grounding DINO, its own `<Model>-Edge` repo) to prove it is model-neutral. YOLOE dropped (AGPL-3.0).
- Real cameras; TensorRT 11.5 rebuild of `setup/trt11.sh` from scratch (the shared build was made against 11.4 headers and runs on 11.5).

## Stuck
