import os

import numpy as np
import tensorrt as trt
import torch

NMS_IOU = 0.6
MASK_OVERSAMPLE = 2.0
TORCH_DT = {trt.float16: torch.float16, trt.float32: torch.float32, trt.bool: torch.bool, trt.int64: torch.int64, trt.int32: torch.int32}
_RT = trt.Runtime(trt.Logger(trt.Logger.ERROR))


class Trt:
    def __init__(self, path):
        self.engine = _RT.deserialize_cuda_engine(open(path, "rb").read())
        assert self.engine is not None, f"{path} does not load in TensorRT {trt.__version__}"
        self.ctx = self.engine.create_execution_context()
        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        self.inputs = [n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT]
        self.outputs = [n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT]
        self.dtype = {n: TORCH_DT[self.engine.get_tensor_dtype(n)] for n in names}

    def run(self, stream, **inputs):
        for n, t in inputs.items():
            self.ctx.set_input_shape(n, tuple(t.shape))
            self.ctx.set_tensor_address(n, t.data_ptr())
        outs = {n: torch.empty(tuple(self.ctx.get_tensor_shape(n)), dtype=self.dtype[n], device="cuda") for n in self.outputs}
        for n, t in outs.items():
            self.ctx.set_tensor_address(n, t.data_ptr())
        assert self.ctx.execute_async_v3(stream.cuda_stream)
        return outs


class Head:
    def __init__(self, m, use_graph=True):
        h = m["head"]
        self.trt = Trt(os.path.join(m["folder"], h["engine"]))
        self.names = h["inputs"], h["classes"], h["outputs"]
        self.max_rows = h["max_rows"]
        e = self.trt.engine
        self.stage = {}
        for k, v in h["inputs"].items():
            shp = tuple(e.get_tensor_shape(v))[1:]
            self.stage[v] = torch.empty((self.max_rows,) + shp, dtype=torch.float16, device="cuda")
        self.stage[h["classes"]["features"]] = torch.empty((self.max_rows, m["classes"]["max_len"], m["classes"]["dim"]), dtype=torch.float16, device="cuda")
        self.stage[h["classes"]["mask"]] = torch.empty((self.max_rows, m["classes"]["max_len"]), dtype=torch.bool, device="cuda")
        det, msk = h["outputs"]["detections"], h["outputs"]["masks"]
        self.det_buf = torch.empty((self.max_rows,) + tuple(e.get_tensor_shape(det))[1:], dtype=torch.float16, device="cuda")
        self.msk_buf = torch.empty((self.max_rows,) + tuple(e.get_tensor_shape(msk))[1:], dtype=torch.float16, device="cuda")
        self.stream = torch.cuda.Stream()
        self.use_graph = use_graph
        self.graphs = {}

    def enqueue(self, rows):
        if self.use_graph:
            g = self.graphs.get(rows)
            if g is None:
                self._enqueue(rows)
                self.stream.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=self.stream):
                    self._enqueue(rows)
                self.graphs[rows] = g
            g.replay()
            return
        self._enqueue(rows)

    def _enqueue(self, rows):
        t = self.trt
        h = self.names
        for n, buf in self.stage.items():
            t.ctx.set_input_shape(n, (rows,) + tuple(buf.shape[1:]))
            t.ctx.set_tensor_address(n, buf.data_ptr())
        t.ctx.set_tensor_address(h[2]["detections"], self.det_buf.data_ptr())
        t.ctx.set_tensor_address(h[2]["masks"], self.msk_buf.data_ptr())
        assert t.ctx.execute_async_v3(self.stream.cuda_stream)


def nms_xyxy(boxes, scores, thr=NMS_IOU):
    order = np.argsort(-scores, kind="stable")
    keep = []
    for i in order:
        ok = True
        for j in keep:
            ix = min(boxes[i, 2], boxes[j, 2]) - max(boxes[i, 0], boxes[j, 0])
            iy = min(boxes[i, 3], boxes[j, 3]) - max(boxes[i, 1], boxes[j, 1])
            if ix <= 0 or iy <= 0:
                continue
            inter = ix * iy
            a = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
            b = (boxes[j, 2] - boxes[j, 0]) * (boxes[j, 3] - boxes[j, 1])
            if inter / (a + b - inter) > thr:
                ok = False
                break
        if ok:
            keep.append(i)
    return keep


def box_mask(mask, bx, by, bw, bh):
    mh, mw = mask.shape
    ow = max(2, int(np.ceil(bw * MASK_OVERSAMPLE - 1e-3)))
    oh = max(2, int(np.ceil(bh * MASK_OVERSAMPLE - 1e-3)))
    u = bx + (np.arange(ow) + 0.5) * bw / ow - 0.5
    v = by + (np.arange(oh) + 0.5) * bh / oh - 0.5
    iu, iv = np.floor(u).astype(np.int64), np.floor(v).astype(np.int64)
    fu, fv = (u - iu).astype(np.float32), (v - iv).astype(np.float32)
    x0, x1 = np.clip(iu, 0, mw - 1), np.clip(iu + 1, 0, mw - 1)
    y0, y1 = np.clip(iv, 0, mh - 1), np.clip(iv + 1, 0, mh - 1)
    top = mask[y0][:, x0] * (1 - fu) + mask[y0][:, x1] * fu
    bot = mask[y1][:, x0] * (1 - fu) + mask[y1][:, x1] * fu
    return (top * (1 - fv)[:, None] + bot * fv[:, None]).astype(np.float32)
