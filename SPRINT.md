# SPRINT (2026-12-20)

## Doing
- 2026-12-20: split from SAM3-Edge (`deepstream/`, history kept with filter-repo, 16 commits); GitHub repo private for now. Pipelines read `manifest.json` (contract `ovd/1`, canonical in this README), parser and text encoder are model-neutral, `run_baked.py` never builds an engine. Both pipelines run on a local file with the SAM3 420 engines (renamed `sam3_420_baked_*`, `sam3_420_text`); masks are drawn, and objects a camera did not ask for draw none (checked on frames of both pipelines).
- 2026-12-20: fake RTSP (`rtspt://`, 2 cameras) run with both pipelines on the rebuilt engines (all three have the mask cross-attention): per-camera filtering, boxes, labels and masks right; `baked` class change (cam0 car/cam1 truck swapped) applied at once with the same engine; `text` change (car/person -> truck/cow) applied after the reload, `cow 0.97` on the cow. Parser test passes.
- SAM3-Edge no longer carries `deepstream/`; class modes are `baked` and `text` only (prompt-free parked in SAM3-Edge research).

## Decisions for the user
- When to make the repo public.

## Next
- Live `text` change over RTSP: `set()` returns in 0.02 s but `nvinfer` reloads the 968 MB engine 11-15 s later while the stream stalls, and until then the new labels sit on the old features (people labelled `cow`). Find out whether the reload can be made faster or hidden (swap the labels only after the reload).
- A second exporter on the contract (Grounding DINO, its own `<Model>-Edge` repo) to prove it is model-neutral. YOLOE dropped (AGPL-3.0).
- Real cameras; TensorRT 11.5 rebuild of `setup/trt11.sh` from scratch (the shared build was made against 11.4 headers and runs on 11.5).

## Stuck
