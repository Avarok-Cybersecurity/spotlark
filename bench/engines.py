"""One class per engine. Imports sit inside the classes: a cold start pays only for its own."""
import os
import time

SIDE = 640
CONF = 0.25


def mark(name):
    print(f"@{name}", flush=True)


class Base:
    """decode -> prepare -> infer -> after, each timed by the caller."""

    reduce = False

    def __init__(self, model, threads):
        import cv2
        import numpy as np
        self.cv2, self.np, self.threads = cv2, np, threads
        self.setup(model)

    def decode(self, path):
        flag = self.cv2.IMREAD_REDUCED_COLOR_4 if self.reduce else self.cv2.IMREAD_COLOR
        return self.cv2.imread(path, flag)

    def prepare(self, image):
        small = self.cv2.resize(image, (SIDE, SIDE), interpolation=self.cv2.INTER_LINEAR)
        chw = small[:, :, ::-1].transpose(2, 0, 1)
        blob = self.np.ascontiguousarray(chw, dtype=self.np.float32)
        blob *= 1.0 / 255.0
        h, w = image.shape[:2]
        return blob[None], self.np.array([[w, h]], dtype=self.np.float32)

    def after(self, raw, conf=CONF):
        labels, boxes, scores = raw
        keep = scores[0] >= conf
        return boxes[0][keep], scores[0][keep], labels[0][keep]


class Ort(Base):
    def setup(self, model):
        import onnxruntime as ort
        mark("imported")
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.intra_op_num_threads = self.threads
        self.session = ort.InferenceSession(model, options, providers=["CPUExecutionProvider"])

    def infer(self, inputs):
        return self.session.run(None, {"images": inputs[0], "orig_target_sizes": inputs[1]})


class Openvino(Base):
    hint = "LATENCY"

    def setup(self, model):
        import openvino as ov
        mark("imported")
        core = ov.Core()
        if os.environ.get("OV_CACHE"):
            core.set_property({"CACHE_DIR": os.environ["OV_CACHE"]})
        self.ov = ov
        self.compiled = core.compile_model(model, "CPU", {"PERFORMANCE_HINT": self.hint})

    def infer(self, inputs):
        out = self.compiled(list(inputs))
        return [out[i] for i in range(3)]


class OpenvinoThroughput(Openvino):
    hint = "THROUGHPUT"


class Torch(Base):
    def setup(self, model):
        import torch
        mark("torch")
        torch.set_num_threads(self.threads)
        from dfine import load
        mark("imported")
        self.torch, self.net = torch, load()

    def infer(self, inputs):
        with self.torch.inference_mode():
            return [t.numpy() for t in self.net(*map(self.torch.from_numpy, inputs))]


class TorchAot(Base):
    """PyTorch's own ahead-of-time compiled package of the network."""

    def setup(self, model):
        import torch
        mark("imported")
        torch.set_num_threads(self.threads)
        self.torch = torch
        self.net = torch._inductor.aoti_load_package(model)

    infer = Torch.infer


class RawYolo(Ort):
    """The other package's exported network, run without that package: shows its own overhead."""

    def prepare(self, image):
        h, w = image.shape[:2]
        scale = SIDE / max(h, w)
        nh, nw = round(h * scale), round(w * scale)
        canvas = self.np.full((SIDE, SIDE, 3), 114, self.np.uint8)
        top, left = (SIDE - nh) // 2, (SIDE - nw) // 2
        canvas[top:top + nh, left:left + nw] = self.cv2.resize(image, (nw, nh))
        blob = self.np.ascontiguousarray(canvas[:, :, ::-1].transpose(2, 0, 1), self.np.float32)
        blob *= 1.0 / 255.0
        return blob[None], (self.np.array([left, top] * 2), scale)

    def infer(self, inputs):
        blob, place = inputs
        return self.session.run(None, {self.session.get_inputs()[0].name: blob})[0][0], place

    def after(self, raw, conf=CONF):
        rows, (shift, scale) = raw
        rows = rows[rows[:, 4] >= conf]
        return (rows[:, :4] - shift) / scale, rows[:, 4], rows[:, 5]


class Ultralytics:
    """The package as its documentation shows it: build a model, call it on a path."""

    def __init__(self, model, threads):
        from ultralytics import YOLO
        mark("imported")
        self.model = YOLO(model)

    def __call__(self, source, **kw):
        return self.model.predict(source, verbose=False, **kw)


ENGINES = {
    "torch": Torch, "torch-aot": TorchAot, "ort": Ort, "ov": Openvino, "ov-tput": OpenvinoThroughput,
    "raw-yolo": RawYolo,
    "ul": Ultralytics, "ul-onnx": Ultralytics, "ul-ov": Ultralytics,
}


def clock():
    return time.perf_counter()
