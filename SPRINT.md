# SPRINT (2026-12-22)

## Doing
- Checked on files and fake RTSP (2 cameras): `run_baked.py`, `run_text.py` (also with an empty prompt = prompt-free), `run_external.py` (plugin v2: generation tag, plugin from the engine folder, own-stream sync; a class change every 0.4 s that reorders slots gives no cross labels), a non-square engine (`sam3_1344x672_baked_person`, `infer-dims=3;672;1344`). `masks = false` for baked: masks cost 0.5-2% at these speeds.
- `run_text.py` vs `run_external.py` (672, 2 cameras, 1 class each, interval 0): 7.59 vs 6.18 fps, VRAM 3.9 vs 2.6 GB; external runs all K slots, `text` only the rows in use (SAM3-Edge NOTES section 4).

## Next
- Proposed: keep both, `run_text.py` by default, `run_external.py` for a tight GPU or a fixed small K (user to confirm).
- Contract: `input.width`/`height` and `classes.external.generation` are optional fields added without bumping `ovd/1`; bump or keep (user).
- Keep the head's rows bounded: 4 cameras x 2 classes at `max_rows` 8; more needs a head built with a larger `max_rows` (about 48 MiB VRAM per row).
- A C++ probe instead of the Python one is probably not worth it: the head (about 5.7 ms per row) dominates.
- Real cameras; TensorRT 11.5 rebuild of `setup/trt11.sh` from scratch (the shared build was made against 11.4 headers and runs on 11.5).

## Stuck
