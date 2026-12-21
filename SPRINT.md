# SPRINT (2026-12-21)

## Doing
- Nothing running. `run_baked.py` and `run_text.py` checked on files and fake RTSP (2 cameras): per-camera filtering, boxes, labels, masks, live class changes. `run_text.py` 50.8 fps total with masks (2 file cameras, interval 2); class change 0.5-0.6 s for cached classes, 6.6 s for new ones, no stall, no wrong label. Fake RTSP gives only ~9 fps (the source, not the pipeline). Parser test passes.
- Not run yet: an empty `text` prompt (prompt-free, `prompts/object.pt`).
- `run_external.py` prototype (baked engine with the SAM3-Edge text plugin in stock `nvinfer`): numbers in README.

## Decisions for the user
- When to make the repo public.

## Next
- A C++ probe instead of the Python one is probably not worth it: the head (about 5.7 ms per row) dominates; revisit if the probe's host time shows in `[probe]` stats with many cameras.
- Keep the head's rows bounded: 4 cameras x 2 classes at `max_rows` 8; more needs a head built with a larger `max_rows` (about 48 MiB VRAM per row).
- A second exporter on the contract (Grounding DINO, its own `<Model>-Edge` repo) to prove it is model-neutral. YOLOE dropped (AGPL-3.0).
- Real cameras; TensorRT 11.5 rebuild of `setup/trt11.sh` from scratch (the shared build was made against 11.4 headers and runs on 11.5).
- External text to production (plan in SAM3-Edge `SPRINT.md`): the generation tag goes into the contract (README first), `run_external.py` syncs only the encoder stream (the 0.3 s switch is a device-wide sync), loads the plugin `.so` named in the manifest instead of `plugin` in the config, and is tested with a class change every frame on 2 cameras.
- Run `run_text.py` once with an empty prompt (prompt-free path, untested).

## Stuck
