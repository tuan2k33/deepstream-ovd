# SPRINT (2026-12-20)

## Doing
- 2026-12-20: split from SAM3-Edge (`deepstream/`, history kept with filter-repo, 16 commits); GitHub repo private for now. Pipelines read `manifest.json` (contract `ovd/1`, canonical in this README), parser and text encoder are model-neutral, `run_baked.py` never builds an engine. Both pipelines run on a local file with the SAM3 420 engines (renamed `sam3_420_baked_*`, `sam3_420_text`); masks are drawn, and objects a camera did not ask for draw none (checked on frames of both pipelines).
- SAM3-Edge no longer carries `deepstream/`; class modes are `baked` and `text` only (prompt-free parked in SAM3-Edge research).

## Decisions for the user
- When to make the repo public.

## Next
- RTSP sources (`test/rtsp_serve.py`) with the new code: only file sources were run after the split.
- A second exporter on the contract (YOLOE or Grounding DINO) to prove it is model-neutral.
- Real cameras; TensorRT 11.5 rebuild of `setup/trt11.sh` from scratch (the shared build was made against 11.4 headers and runs on 11.5).

## Stuck
