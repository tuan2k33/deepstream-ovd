# SPRINT (2026-12-23)

## Goal

(nháp, chờ user xác nhận)

With the plugin-slot `text` mode (`ovd/2`) in place: real cameras, and a from-scratch rebuild of `setup/trt11.sh` on TensorRT 11.5.

## Done when

(chờ user điền)

## Doing
- `ovd/2` is now the plugin-slot `text` mode (`run_text.py`, engine `sam3_672_text4`, shared encoder `sam3_text_encoder/`). Checked: `output/textcheck/` (2 file cameras, cam1 prompt-free, a live class change).
- Earlier checks still valid for `run_baked.py`: files and fake RTSP, a non-square engine (`infer-dims=3;672;1344`; SAM3-Edge now exports square ones only). `masks = false` for baked: masks cost 0.5-2% at these speeds.
- Speed of `text` (672, 2 cameras, 1 class each, interval 0, K = 4), measured before 2026-12-23: 6.18 fps, 2.6 GB VRAM, all K slots run.
- 2026-12-23: the new `sam3_672_text4` runs only the slots in use (143 / 159 / 188 ms per image for 1 / 2 / 3-4 classes). Checked here with 2 file sources and live changes 1 -> 2 -> 4 -> 1 classes, no code change.

## Next
- Real cameras; TensorRT 11.5 rebuild of `setup/trt11.sh` from scratch (the shared build was made against 11.4 headers and runs on 11.5).

## Stuck
- Nothing.
