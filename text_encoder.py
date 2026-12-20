import json
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import tensorrt as trt
from cuda.bindings import runtime as cudart
from tokenizers import Tokenizer


def _ck(ret):
    err, *rest = ret if isinstance(ret, tuple) else (ret,)
    if err != cudart.cudaError_t.cudaSuccess:
        raise RuntimeError(f"CUDA: {err}")
    return rest[0] if len(rest) == 1 else rest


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
    def __init__(self, m):
        c = m["classes"]
        te = c["text_encoder"]
        self.max_len, self.dim, self.k_max, self.rows = c["max_len"], c["dim"], c["k_max"], m["max_batch"]
        self.names = te["inputs"]["ids"], te["inputs"]["mask"], te["outputs"]["features"], te["outputs"]["mask"]
        self.slot_inputs = c["inputs"]["features"], c["inputs"]["mask"]
        self.tokenizer = load_tokenizer(te["tokenizer"], self.max_len)
        path = os.path.join(m["folder"], te["engine"])
        self.engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(open(path, "rb").read())
        assert self.engine is not None, f"{path} does not load in TensorRT {trt.__version__}"
        self.ctx = self.engine.create_execution_context()
        self.dtypes = [np.dtype(trt.nptype(self.engine.get_tensor_dtype(n))) for n in self.names]
        self.stream = _ck(cudart.cudaStreamCreate())
        shapes = [(1, self.max_len)] * 2 + [(1, self.max_len, self.dim), (1, self.max_len)]
        self.host = [np.zeros(s, d) for s, d in zip(shapes, self.dtypes)]
        self.dev = [_ck(cudart.cudaMalloc(h.nbytes)) for h in self.host]
        for n, s, p in zip(self.names, shapes, self.dev):
            if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT:
                self.ctx.set_input_shape(n, s)
            self.ctx.set_tensor_address(n, p)
        self._cache = {}

    def tokens(self, text):
        enc = self.tokenizer.encode(text)
        return np.array([enc.ids], np.int64), np.array([enc.attention_mask], np.int64)

    def encode(self, text):
        if text in self._cache:
            return self._cache[text]
        ids, mask = self.tokens(text)
        H2D, D2H = cudart.cudaMemcpyKind.cudaMemcpyHostToDevice, cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost
        for i, a in enumerate((ids, mask)):
            self.host[i][...] = a.astype(self.dtypes[i])
            _ck(cudart.cudaMemcpyAsync(self.dev[i], self.host[i].ctypes.data, self.host[i].nbytes, H2D, self.stream))
        assert self.ctx.execute_async_v3(stream_handle=int(self.stream))
        for i in (2, 3):
            _ck(cudart.cudaMemcpyAsync(self.host[i].ctypes.data, self.dev[i], self.host[i].nbytes, D2H, self.stream))
        _ck(cudart.cudaStreamSynchronize(self.stream))
        out = self.host[2][0].copy(), self.host[3][0].astype(np.uint8)
        self._cache[text] = out
        return out

    def write_snapshot(self, classes, prefix, gen):
        assert len(classes) <= self.k_max, f"{len(classes)} classes > k_max {self.k_max}"
        feat = np.zeros((self.rows, self.k_max, self.max_len, self.dim), self.dtypes[2])
        mask = np.zeros((self.rows, self.k_max, self.max_len), np.uint8)
        for k, cls in enumerate(classes):
            feat[:, k], mask[:, k] = self.encode(cls)
        feat.tofile(f"{prefix}g{gen}_{self.slot_inputs[0]}.bin")
        mask.tofile(f"{prefix}g{gen}_{self.slot_inputs[1]}.bin")
        tmp = prefix + "meta.txt.tmp"
        with open(tmp, "w") as f:
            f.write(f"{self.rows} {self.k_max} {gen}\n")
        os.replace(tmp, prefix + "meta.txt")
        for old in (gen - 4,):
            for n in self.slot_inputs:
                try:
                    os.remove(f"{prefix}g{old}_{n}.bin")
                except FileNotFoundError:
                    pass

    def close(self):
        for p in self.dev:
            cudart.cudaFree(p)
        cudart.cudaStreamDestroy(self.stream)
