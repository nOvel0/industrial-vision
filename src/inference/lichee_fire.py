"""Smoke/fire detection via the TH1520 SHL bridge."""

import ctypes
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from src.inference.types import Detection
from src.monitoring.benchmark import benchmark

SIZE = 640
STRIDES = (8, 16, 32)
CLASSES = {0: "smoke", 1: "fire"}
SHAPES = [(1, channels, SIZE // stride, SIZE // stride)
          for stride in STRIDES for channels in (64, len(CLASSES))]


def letterbox(frame):
    height, width = frame.shape[:2]
    gain = SIZE / max(height, width)
    w, h = round(width * gain), round(height * gain)
    left, top = (SIZE - w) // 2, (SIZE - h) // 2
    canvas = np.full((SIZE, SIZE, 3), 114, np.uint8)
    canvas[top:top + h, left:left + w] = cv2.resize(frame, (w, h))
    return canvas, gain, left, top


def decode(outputs, confidence):
    detections = []
    for stride, distances, scores in zip(STRIDES, outputs[::2], outputs[1::2], strict=True):
        scores = scores.reshape(len(CLASSES), -1)
        best = scores.max(axis=0)
        cells = np.flatnonzero(best > confidence)
        if not len(cells):
            continue
        distributions = distances.reshape(4, 16, -1)[:, :, cells]
        probabilities = np.exp(distributions - distributions.max(axis=1, keepdims=True))
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        left, top, right, bottom = (probabilities * np.arange(16)[None, :, None]).sum(axis=1)
        grid = SIZE // stride
        x, y = cells % grid + .5, cells // grid + .5
        xyxy = np.stack([x - left, y - top, x + right, y + bottom], axis=1) * stride
        detections.append(np.column_stack((xyxy, best[cells], scores[:, cells].argmax(axis=0))))
    if not detections:
        return np.empty((0, 6))
    boxes = np.concatenate(detections)
    offset = boxes[:, 5:6] * 4096
    xywh = np.column_stack((boxes[:, :2] + offset, boxes[:, 2:4] - boxes[:, :2]))
    kept = cv2.dnn.NMSBoxes(xywh.tolist(), boxes[:, 4].tolist(), confidence, .7)
    return boxes[np.asarray(kept, dtype=np.intp).reshape(-1)][:300]


class LicheeFireDetector:
    names = CLASSES

    def __init__(self, model_path, confidence):
        model_path = Path(model_path).resolve(strict=True)
        if not Path("/dev/vha0").exists():
            raise RuntimeError("TH1520 device /dev/vha0 is unavailable")
        self.confidence = confidence
        lib = self.lib = ctypes.CDLL(str(model_path.with_name("libnpu_model.so")))
        lib.npu_open.argtypes = [ctypes.c_char_p]
        lib.npu_open.restype = ctypes.c_void_p
        lib.npu_output_size.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.npu_output_size.restype = ctypes.c_int
        lib.npu_run.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        lib.npu_run.restype = ctypes.c_float
        self.handle = lib.npu_open(str(model_path).encode())
        if not self.handle:
            raise RuntimeError(f"SHL could not load {model_path}")
        self.sizes = [int(np.prod(shape)) for shape in SHAPES]
        if any(lib.npu_output_size(self.handle, i) != size for i, size in enumerate(self.sizes)):
            raise RuntimeError("Wrong output sizes for the smoke/fire graph")
        if lib.npu_output_size(self.handle, len(self.sizes)) != -1:
            raise RuntimeError("Unexpected extra output in the smoke/fire graph")
        self.buffer = np.empty(sum(self.sizes), dtype=np.float32)
        self.outputs = [array.reshape(shape) for array, shape in zip(
            np.split(self.buffer, np.cumsum(self.sizes)[:-1]), SHAPES, strict=True)]

    def predict(self, frame):
        start = perf_counter()
        boxed, gain, left, top = letterbox(frame)
        pixels = np.ascontiguousarray(boxed[:, :, ::-1].transpose(2, 0, 1))
        prepared = perf_counter()
        if self.lib.npu_run(self.handle, pixels.ctypes.data, self.buffer.ctypes.data) < 0:
            raise RuntimeError("Ошибка выполнения графа дыма и огня TH1520")
        inferred = perf_counter()
        height, width = frame.shape[:2]
        result = []
        for x1, y1, x2, y2, confidence, cls in decode(self.outputs, self.confidence):
            cls = int(cls)
            result.append(Detection(
                cls, self.names[cls], float(confidence),
                int(np.clip((x1 - left) / gain, 0, width)), int(np.clip((y1 - top) / gain, 0, height)),
                int(np.clip((x2 - left) / gain, 0, width)), int(np.clip((y2 - top) / gain, 0, height)),
            ))
        benchmark.record_model({
            "preprocess": 1000 * (prepared - start),
            "inference": 1000 * (inferred - prepared),
            "postprocess": 1000 * (perf_counter() - inferred),
        })
        return result
