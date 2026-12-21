import json
import os
from pathlib import Path

CONTRACTS = {"baked": "ovd/1", "text": "ovd/2"}
ROOT = Path(__file__).resolve().parent
PLUGIN = ROOT / "parser" / "libovd_parser.so"
NONE_PLUGIN = ROOT / "parser" / "libovd_none.so"
INFER_DIR = ROOT / "output" / "nvinfer"
SCALING_FILTER = 1


def norm(name):
    return " ".join(name.lower().split())


def load(folder):
    folder = os.path.abspath(folder)
    path = os.path.join(folder, "manifest.json")
    with open(path) as f:
        m = json.load(f)
    if m.get("contract") not in CONTRACTS.values():
        raise ValueError(f"{path}: contract {m.get('contract')!r}, this pipeline reads {', '.join(CONTRACTS.values())}")
    if CONTRACTS.get(m["classes"].get("mode")) != m["contract"]:
        raise ValueError(f"{path}: class mode {m['classes'].get('mode')!r} does not belong to contract {m['contract']}")
    if m["input"].get("resize", "stretch") != "stretch":
        raise ValueError(f"{path}: resize {m['input']['resize']!r} is not supported, only stretch")
    m["folder"] = folder
    return m


def scan(root):
    out = []
    for d in sorted(os.listdir(root)):
        folder = os.path.join(root, d)
        if os.path.isfile(os.path.join(folder, "manifest.json")):
            try:
                out.append(load(folder))
            except (ValueError, KeyError, json.JSONDecodeError) as e:
                print(f"[engines] skipped {folder}: {e}", flush=True)
    return out


def camera_union(camera_classes):
    return list(dict.fromkeys(c for cam in sorted(camera_classes) for c in camera_classes[cam]))


def input_wh(inp):
    """(width, height) of a manifest input: width and height, or the older square size."""
    return (inp["width"], inp["height"]) if "width" in inp else (inp["size"], inp["size"])


def parse_size(v):
    """A config size, S or WxH, as (width, height); None when empty."""
    v = (v or "").strip().lower()
    if not v or v == "0":
        return None
    w, _, h = v.partition("x")
    return (int(w), int(h or w))


def pick_baked(root, classes, size=None, model=None):
    want = {norm(c) for c in classes}
    found = []
    for m in scan(root):
        c = m["classes"]
        if c.get("mode") != "baked" or not os.path.exists(os.path.join(m["folder"], m["engine"])):
            continue
        if size is not None and input_wh(m["input"]) != tuple(size) or model and m.get("model") != model:
            continue
        labels = {norm(l) for l in c["labels"]}
        if want <= labels:
            found.append((len(labels), m["folder"], m))
    return min(found, key=lambda x: x[:2])[2] if found else None


def class_ids(labels, camera_classes):
    index = {norm(l): i for i, l in enumerate(labels)}
    return {cam: [index[norm(c)] for c in classes] for cam, classes in camera_classes.items()}


def write_infer_config(m, batch_size, conf, num_classes, masks=True):
    INFER_DIR.mkdir(parents=True, exist_ok=True)
    path = INFER_DIR / (os.path.basename(m["folder"]) + ".txt")
    inp, outs = m["input"], m["outputs"]
    W, H = input_wh(inp)
    masks = masks and bool(outs.get("masks"))
    blobs = ";".join([outs["detections"]] + ([outs["masks"]] if masks else []))
    parser = "parse-bbox-instance-mask-func-name=OvdParseBoxesMasks\noutput-instance-mask=1" if masks else "parse-bbox-func-name=OvdParseBoxes"
    color = {"RGB": 0, "BGR": 1}[inp.get("color", "RGB")]
    mean = inp["mean"]
    path.write_text(f"""\
[property]
gpu-id=0
model-engine-file={os.path.join(m['folder'], m['engine'])}
num-detected-classes={num_classes}
batch-size={batch_size}
net-scale-factor={inp['scale']}
offsets={mean};{mean};{mean}
model-color-format={color}
infer-dims=3;{H};{W}
maintain-aspect-ratio=0
scaling-filter={SCALING_FILTER}
network-mode=2
process-mode=1
network-type={3 if masks else 0}
segmentation-threshold=0.5
cluster-mode=4
gie-unique-id=1
output-blob-names={blobs}
{parser}
custom-lib-path={PLUGIN}

[class-attrs-all]
pre-cluster-threshold={conf}
""")
    return str(path)


def write_backbone_config(m, batch_size):
    INFER_DIR.mkdir(parents=True, exist_ok=True)
    path = INFER_DIR / (os.path.basename(m["folder"]) + "_backbone.txt")
    inp = m["input"]
    W, H = input_wh(inp)
    mean = inp["mean"]
    color = {"RGB": 0, "BGR": 1}[inp.get("color", "RGB")]
    path.write_text(f"""\
[property]
gpu-id=0
model-engine-file={os.path.join(m['folder'], m['backbone']['engine'])}
batch-size={batch_size}
net-scale-factor={inp['scale']}
offsets={mean};{mean};{mean}
model-color-format={color}
infer-dims=3;{H};{W}
maintain-aspect-ratio=0
scaling-filter={SCALING_FILTER}
network-mode=2
process-mode=1
network-type=0
parse-bbox-func-name=OvdParseNone
custom-lib-path={NONE_PLUGIN}
num-detected-classes=1
output-tensor-meta=1
disable-output-host-copy=1
gie-unique-id=1
""")
    return str(path)
