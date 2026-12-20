# SPRINT (2026-12-20)

## Doing
- 2026-12-20: split from SAM3-Edge (`deepstream/`, history kept, 16 commits), local only. Pipelines read `manifest.json` (contract `ovd/1`), parser and text encoder are model-neutral, `run_baked.py` never builds an engine. Both pipelines run on a local file with the SAM3 420 engines; masks are drawn now.

## Decisions for the user
- Create the GitHub repo (private first) and push; then remove `deepstream/` from SAM3-Edge and point its README here.
- Where the canonical `ovd/1` definition lives: now in both READMEs (this one and SAM3-Edge's).

## Next
- RTSP sources (`test/rtsp_serve.py`) with the new code: only file sources were run after the split.
- A second exporter on the contract (YOLOE or Grounding DINO) to prove it is model-neutral.
- Hide the masks of objects the per-camera filter hides (they are still drawn; only box and label are cleared).
- `README` links to SAM3-Edge are relative (`../SAM3-Edge`): switch to the GitHub URL once it exists.
- Real cameras; TensorRT 11.5 rebuild of `setup/trt11.sh` from scratch (the shared build was made against 11.4 headers and runs on 11.5).

## Stuck
