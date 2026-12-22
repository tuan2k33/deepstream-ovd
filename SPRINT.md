# SPRINT (2026-12-22)

## Doing
- `ovd/2` is now the plugin-slot `text` mode (`run_text.py`, engines `sam3_672_text{1,2,4}`, shared encoder `sam3_text_encoder/`). Checked: `output/textcheck/` (2 file cameras, cam1 prompt-free, a live class change).
- Earlier checks still valid for `run_baked.py`: files and fake RTSP, a non-square engine (`sam3_1344x672_baked_person`, `infer-dims=3;672;1344`). `masks = false` for baked: masks cost 0.5-2% at these speeds.
- Speed of `text` (672, 2 cameras, 1 class each, interval 0, K = 4): 6.18 fps, 2.6 GB VRAM; every inference runs all K slots (~10 ms per slot and image at 672), so the smallest K that holds the classes is the fastest.

## Next
- Contract: `input.width`/`height` are optional fields added to `ovd/1` without a bump; bump or keep (user).
- Real cameras; TensorRT 11.5 rebuild of `setup/trt11.sh` from scratch (the shared build was made against 11.4 headers and runs on 11.5).

## Stuck
- Running only the k slots in use (data-dependent rows) does not build on TensorRT 11.5 (SAM3-Edge NOTES section 4).
