import json
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch
from tokenizers import Tokenizer

from head import Trt

PROMPT_FREE = ""
PROMPT_FREE_LABEL = "object"
PROMPT_FREE_FILE = Path(__file__).resolve().parent / "prompts" / "object.pt"


def _tokenizer_file(name, filename):
    if os.path.isdir(name):
        path = os.path.join(name, filename)
        return path if os.path.exists(path) else None
    from huggingface_hub import hf_hub_download
    try:
        return hf_hub_download(name, filename)
    except Exception:
        return None


def load_tokenizer(name, max_len):
    tok = Tokenizer.from_file(_tokenizer_file(name, "tokenizer.json"))
    pad = None
    for cfg in ("tokenizer_config.json", "special_tokens_map.json"):
        path = _tokenizer_file(name, cfg)
        if path:
            pad = json.load(open(path)).get("pad_token")
            if pad:
                break
    pad = pad.get("content") if isinstance(pad, dict) else pad
    pad_id = tok.token_to_id(pad) if pad else 0
    tok.enable_padding(length=max_len, pad_id=pad_id, pad_token=pad or "")
    tok.enable_truncation(max_len)
    return tok


class TextEncoder:
    def __init__(self, m, keep=False):
        c = m["classes"]
        te = c["text_encoder"]
        self.keep = keep
        self.max_len = c["max_len"]
        self.ids, self.mask = te["inputs"]["ids"], te["inputs"]["mask"]
        self.feat, self.fmask = te["outputs"]["features"], te["outputs"]["mask"]
        self.tokenizer = load_tokenizer(te["tokenizer"], self.max_len)
        self.path = os.path.join(m["folder"], te["engine"])
        self.trt = None
        self.cache = {}
        d = torch.load(PROMPT_FREE_FILE, map_location="cuda")
        self.cache[PROMPT_FREE] = (d["text_features"][0].half(), d["text_mask"][0].bool())
        self.stream = torch.cuda.Stream()

    def encode(self, names):
        todo = [n for n in dict.fromkeys(names) if n not in self.cache]
        if todo:
            if self.trt is None:
                self.trt = Trt(self.path)
            batch = self.trt.engine.get_tensor_profile_shape(self.ids, 0)[2][0]
            for i in range(0, len(todo), batch):
                chunk = todo[i:i + batch]
                enc = self.tokenizer.encode_batch(chunk)
                ids = torch.tensor([e.ids for e in enc], dtype=torch.int64, device="cuda")
                am = torch.tensor([e.attention_mask for e in enc], dtype=torch.int64, device="cuda")
                with torch.cuda.stream(self.stream):
                    out = self.trt.run(self.stream, **{self.ids: ids, self.mask: am})
                self.stream.synchronize()
                for j, n in enumerate(chunk):
                    self.cache[n] = (out[self.feat][j].clone(), out[self.fmask][j].clone())
            if not self.keep:
                self.trt = None
                torch.cuda.empty_cache()
        return torch.stack([self.cache[n][0] for n in names]), torch.stack([self.cache[n][1] for n in names])
