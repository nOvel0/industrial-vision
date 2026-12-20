"""Run HHB's raw YOLO outputs on TH1520 and decode them on the CPU."""

import ctypes
import hashlib
import json
import logging
from functools import partial
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from ultralytics.utils.ops import process_mask_native, scale_boxes

from src.inference.lichee_fire import SIZE, STRIDES, letterbox
from src.inference.types import Detection
from src.monitoring.benchmark import benchmark

logger = logging.getLogger(__name__)


def forward_layers(layers, x, saved, keep):
    """Follow the same skip connections as Ultralytics' BaseModel."""
    for layer in layers:
        if isinstance(layer.f, int):
            source = x if layer.f == -1 else saved[layer.f]
        else:
            source = [x if index == -1 else saved[index] for index in layer.f]
        x = layer(source)
        if layer.i in keep:
            saved[layer.i] = x
    return x


def raw_outputs(head, features, *, proto_features=False):
    branches = head.one2many
    outputs = []
    for i, feature in enumerate(features):
        outputs.extend((branches["box_head"][i](feature), branches["cls_head"][i](feature).sigmoid()))
        if "mask_head" in branches:
            outputs.append(branches["mask_head"][i](feature))
    if "mask_head" in branches:
        outputs.extend(features if proto_features else (head.proto(features),))
    return tuple(outputs)


def output_specs(class_count, reg_max, mask_dim):
    specs = []
    for stride in STRIDES:
        grid = SIZE // stride
        specs.extend([
            (f"box{stride}", (1, 4 * reg_max, grid, grid)),
            (f"cls{stride}", (1, class_count, grid, grid)),
        ])
        if mask_dim:
            specs.append((f"mask{stride}", (1, mask_dim, grid, grid)))
    if mask_dim:
        specs.append(("proto", (1, mask_dim, SIZE // 4, SIZE // 4)))
    return specs


def candidate_cells(scores, class_count, confidence, classes):
    """Keep the original argmax (over all classes) and strict confidence test."""
    scores = scores.reshape(class_count, -1)
    best = scores.max(axis=0)
    cells = np.flatnonzero(best > confidence)
    labels = scores[:, cells].argmax(axis=0)
    if classes is not None:
        allowed = np.isin(labels, classes)
        cells, labels = cells[allowed], labels[allowed]
    return best, cells, labels


def decode(outputs, class_count, reg_max, mask_dim, confidence, classes, *, candidates=None):
    """Return xyxy, confidence, class ID and optional mask coefficients."""
    levels = []
    for stride in STRIDES:
        if candidates is None:
            best, cells, labels = candidate_cells(outputs[f"cls{stride}"], class_count, confidence, classes)
        else:
            best, cells, labels = candidates[stride]
        if not len(cells):
            continue

        distances = outputs[f"box{stride}"].reshape(4, reg_max, -1)[:, :, cells]
        if reg_max == 1:
            left, top, right, bottom = distances[:, 0]
        else:
            probabilities = np.exp(distances - distances.max(axis=1, keepdims=True))
            probabilities /= probabilities.sum(axis=1, keepdims=True)
            bins = np.arange(reg_max, dtype=np.float32)
            left, top, right, bottom = (probabilities * bins[None, :, None]).sum(axis=1)
        grid = SIZE // stride
        x, y = (cells % grid).astype(np.float32) + .5, (cells // grid).astype(np.float32) + .5
        boxes = np.stack((x - left, y - top, x + right, y + bottom), axis=1) * stride
        rows = [boxes, best[cells, None], labels[:, None].astype(np.float32)]
        if mask_dim:
            rows.append(outputs[f"mask{stride}"].reshape(mask_dim, -1)[:, cells].T)
        levels.append(np.column_stack(rows))

    if not levels:
        return np.empty((0, 6 + mask_dim), dtype=np.float32)

    detections = np.concatenate(levels)
    # Offset boxes by class so an overlap only suppresses boxes of the same class.
    shifted = detections[:, :2] + detections[:, 5:6] * 7680
    xywh = np.column_stack((shifted, detections[:, 2:4] - detections[:, :2]))
    kept = cv2.dnn.NMSBoxes(xywh.tolist(), detections[:, 4].tolist(), confidence, .7)
    return detections[np.asarray(kept, dtype=np.intp).reshape(-1)[:300]]


class ShlSession:
    def __init__(self, path, specs):
        if not Path("/dev/vha0").is_char_device():
            raise RuntimeError("Устройство NPU /dev/vha0 недоступно")
        model_path = (path / "model_int8.bm").resolve(strict=True)
        allocator = path.parent / "libvision_shl_page_alloc.so"
        if allocator.is_file():
            # Load before SHL so the dynamic linker resolves its weak allocator here.
            self.allocator = ctypes.CDLL(str(allocator), mode=ctypes.RTLD_GLOBAL)
        self.lib = lib = ctypes.CDLL(str(path / "libnpu_model.so"))
        lib.npu_open.argtypes = [ctypes.c_char_p]
        lib.npu_open.restype = ctypes.c_void_p
        lib.npu_close.argtypes = [ctypes.c_void_p]
        lib.npu_close.restype = None
        lib.npu_output_size.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.npu_output_size.restype = ctypes.c_int
        lib.npu_run.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        lib.npu_run.restype = ctypes.c_float

        self.handle = lib.npu_open(str(model_path).encode())
        if not self.handle:
            raise RuntimeError(f"SHL не загрузила граф: {model_path}")
        sizes = [int(np.prod(shape)) for _, shape in specs]
        if ([lib.npu_output_size(self.handle, i) for i in range(len(sizes))] != sizes
                or lib.npu_output_size(self.handle, len(sizes)) != -1):
            self.close()
            raise RuntimeError(f"Выходы графа не совпадают со спецификацией: {model_path}")
        self.buffer = np.empty(sum(sizes), dtype=np.float32)
        parts = np.split(self.buffer, np.cumsum(sizes)[:-1])
        self.outputs = {name: part.reshape(shape)
                        for (name, shape), part in zip(specs, parts, strict=True)}

    def run(self, pixels):
        self.last_shl_ms = float(self.lib.npu_run(self.handle, pixels.ctypes.data, self.buffer.ctypes.data))
        if self.last_shl_ms < 0:
            raise RuntimeError("Ошибка выполнения графа TH1520")
        return self.outputs

    def close(self):
        if self.handle:
            self.lib.npu_close(self.handle)
            self.handle = None


class MiddleSession:
    """Second TH1520 graph with three FP32 feature inputs and reusable output buffers."""

    shapes = {4: (1, 128, 80, 80), 6: (1, 128, 40, 40), 10: (1, 256, 20, 20),
              13: (1, 128, 40, 40), 16: (1, 64, 80, 80), 19: (1, 128, 40, 40), 21: (1, 384, 20, 20)}
    signatures = {"middle": ((10, 6, 4), (16, 19, 21)),
                  "11-16": ((10, 6, 4), (13, 16)), "17-21": ((16, 13, 10), (19, 21))}

    def __init__(self, path, sha256, stage="middle"):
        indices, outputs = self.signatures[stage]
        self.inputs = tuple(self.shapes[i] for i in indices)
        self.outputs = tuple(self.shapes[i] for i in outputs)
        info = json.loads((path / "model.json").read_text())
        if (info["sha256"] != sha256 or info["backend"] != stage or
                info["inputs"] != [f"feature{i}" for i in indices] or
                info["outputs"] != [f"feature{i}" for i in outputs] or
                info["input_shapes"] != list(map(list, self.inputs)) or
                info["output_shapes"] != list(map(list, self.outputs))):
            raise ValueError(f"{path}: несовместимый граф {stage}")
        self._open(path, None if stage == "middle" else int(stage.split("-")[0]))

    def _open(self, path, abi):
        self.lib = lib = ctypes.CDLL(str(path / "libmiddle.so"))
        # Check the compiled buffer sizes before passing any pointers to C.
        if abi is not None and lib.middle_stage() != abi:
            raise ValueError(f"{path}: библиотека другого участка")
        lib.middle_open.argtypes = [ctypes.c_char_p]
        lib.middle_open.restype = ctypes.c_void_p
        lib.middle_close.argtypes = [ctypes.c_void_p]
        lib.middle_close.restype = None
        lib.middle_run.argtypes = [ctypes.c_void_p] * 5
        lib.middle_run.restype = ctypes.c_float
        sizes = [int(np.prod(shape)) for shape in self.outputs]
        self.buffer = np.empty(sum(sizes), dtype=np.float32)
        parts = np.split(self.buffer, np.cumsum(sizes)[:-1])
        self.tensors = tuple(torch.from_numpy(part.reshape(shape))
                             for part, shape in zip(parts, self.outputs, strict=True))
        self.handle = lib.middle_open(str(path / "model_int8.bm").encode())
        if not self.handle:
            raise RuntimeError(f"SHL не загрузила граф из {path}")

    def run(self, *features):
        arrays = [t.contiguous() for t in features]
        for tensor, shape in zip(arrays, self.inputs, strict=True):
            if tensor.shape != shape or tensor.dtype != torch.float32 or tensor.device.type != "cpu":
                raise ValueError("Неверный формат входа графа")
        self.last_shl_ms = self.lib.middle_run(
            self.handle, *(t.data_ptr() for t in arrays), *([None] * (3-len(arrays))), self.buffer.ctypes.data)
        if not 0 <= self.last_shl_ms < float("inf"):
            raise RuntimeError("Ошибка выполнения графа на TH1520")
        return self.tensors

    def close(self):
        if self.handle:
            self.lib.middle_close(self.handle)
            self.handle = None


class PartSession(MiddleSession):
    def __init__(self, path, sha256, stage):
        raw = (path / "model.json").read_bytes()
        meta = json.loads(raw)
        if (meta["sha256"] != sha256 or meta["backend"] != stage or meta["role"] != path.parent.name
                or not (path / 'model_int8.bm').is_file()):
            raise ValueError(f"{path}: несовместимый граф")
        self.inputs = tuple(map(tuple, meta["input_shapes"]))
        self.outputs = tuple(map(tuple, meta["output_shapes"]))
        if not (1 <= len(self.inputs) <= 3 and 1 <= len(self.outputs) <= 3):
            raise ValueError("Invalid graph arity")
        self._open(path, int(hashlib.sha256(raw).hexdigest()[:7], 16))


class SplitNeck:
    """Two independent NPU sessions. CPU sections reuse the same fused weights and skip inputs."""

    parts = None

    def __init__(self, path, sha256, tail, mode):
        self.role = path.name
        self.cpu = {"11-16": tail[1:7], "17-21": tail[7:12]}
        requested = {"first": ("11-16",), "second": ("17-21",),
                     "both": ("11-16", "17-21"), "off": ()}[mode]
        self.sessions = {}
        for stage in requested:
            try:
                self.sessions[stage] = MiddleSession(path / stage, sha256, stage)
            except (OSError, ValueError, RuntimeError, KeyError, AttributeError, TypeError) as error:
                logger.warning("%s %s: CPU, граф недоступен (%s)", self.role, stage, error)
        for stage in self.cpu:
            print(self.role, stage, "NPU" if stage in self.sessions else "CPU", flush=True)

    def run(self, f10, f6, f4):
        saved = {10: f10, 6: f6, 4: f4}
        self.last_shl_ms = self.npu_ms = 0.
        self.times = {}
        for stage, layers in self.cpu.items():
            indices, outputs = MiddleSession.signatures[stage]
            session = self.sessions.get(stage)
            start = perf_counter()
            shl = 0.
            if session is not None:
                try:
                    values = session.run(*(saved[i] for i in indices))
                    saved.update(zip(outputs, values, strict=True))
                    shl = session.last_shl_ms
                except (RuntimeError, ValueError, OSError) as error:
                    logger.warning("%s %s: ошибка NPU, перехожу на CPU (%s)", self.role, stage, error)
                    self.sessions.pop(stage).close()
                    session = None
                self.npu_ms += (perf_counter() - start) * 1000
            if session is None:
                if self.parts and (stage == "11-16" or self.role == "ppe"):
                    self.parts.neck(stage, saved)
                else:
                    forward_layers(layers, saved[indices[0]], saved, outputs)
            self.last_shl_ms += shl
            self.times[stage] = (perf_counter() - start) * 1000
            self.times[stage + "_shl"] = shl
            self.times[stage + "_on_npu"] = int(session is not None)
        return saved[16], saved[19], saved[21]

    def close(self):
        for session in self.sessions.values():
            session.close()


class LicheeModel:
    def __init__(self, path, source_weights, confidence, imgsz, classes=None):
        metadata = json.loads((path / "model.json").read_text())
        if (metadata["weights"] != source_weights.name or imgsz != SIZE
                or metadata["input_size"] != SIZE
                or hashlib.sha256(source_weights.read_bytes()).hexdigest() != metadata["sha256"]):
            raise ValueError(f"{path}: ожидался граф для {source_weights.name} с входом {imgsz}")
        self.names = {int(key): name for key, name in metadata["names"].items()}
        self.reg_max = metadata["reg_max"]
        self.mask_dim = metadata["mask_dim"]
        self.backend = metadata["backend"]
        self.confidence = confidence
        self.classes = classes
        self.role = path.name
        self.inferred = False
        self.specs = output_specs(len(self.names), self.reg_max, self.mask_dim)
        self.tail = None
        self.proto = None
        features = metadata.get("features")
        proto_features = metadata.get("cpu_proto_features")
        if features is not None or proto_features is not None:
            from types import MethodType

            from ultralytics import YOLO

            network = YOLO(str(source_weights)).model.eval().float().fuse(verbose=False)
        if features is not None:
            self.tail = network.model[metadata["tail_start"]:]
            head = self.tail[-1]
            head.forward = MethodType(partial(raw_outputs, proto_features=bool(self.mask_dim)), head)
            self.tail_output_names = [name for name, _ in self.specs]
            if self.mask_dim:
                self.proto = head.proto
                self.proto_inputs = [f"proto_feature{stride}" for stride in STRIDES]
                self.tail_output_names[-1:] = self.proto_inputs
            self.keep = set(network.save)
            self.feature_indices = [feature["index"] for feature in features]
            npu_specs = [(f"feature{feature['index']}", feature["shape"]) for feature in features]
        elif proto_features is not None:
            self.proto = network.model[-1].proto
            proto_specs = [(feature["name"], feature["shape"]) for feature in proto_features]
            self.proto_inputs = [name for name, _ in proto_specs]
            npu_specs = [spec for spec in self.specs if spec[0] != "proto"] + proto_specs
            self.backend = "hybrid+cpu_proto"
        else:
            npu_specs = self.specs
        self.sha256 = metadata["sha256"]
        self.middle = None
        self.session = ShlSession(path, npu_specs)

    def enable_middle(self, path, split=None):
        if (self.backend != "backbone" or self.feature_indices != [4, 6, 9] or
                [layer.i for layer in self.tail] != list(range(10, 24)) or
                self.tail[-2].f != -1 or self.tail[-1].f != [16, 19, 22]):
            raise ValueError(f"{self.role}: для второго графа нужен backbone 0–9")
        if split is not None:
            if self.role not in ("ppe", "spill") or self.tail[8].f != [-1, 13] or self.tail[11].f != [-1, 10]:
                raise ValueError(f"{self.role}: несовместимые связи для разделения графа")
            self.middle = SplitNeck(path, self.sha256, self.tail, split)
            self.backend = "backbone+split:" + split
            return
        self.middle = MiddleSession(path, self.sha256)
        self.backend = "backbone+middle"
        logger.info("%s: NPU 0–9, CPU 10, NPU 11–21, CPU 22–23", self.role)

    parts = None

    def enable_parts(self, path, mode):
        from src.inference.lichee_parts import PartRunner
        if self.middle is None or self.tail is None:
            raise ValueError(f"{self.role}: iv5 graphs required")
        self.parts = PartRunner(path, self.sha256, self.tail, mode, PartSession)
        if isinstance(self.middle, SplitNeck):
            self.middle.parts = self.parts

    def forward(self, pixels, *, select=None):
        if self.parts:
            self.parts.reset()
        start = perf_counter()
        outputs = self.session.run(pixels)
        self.session_ms = (perf_counter() - start) * 1000
        self.middle_ms = 0.0
        self.tail_ms = 0.0
        if self.tail is None:
            return outputs
        features = {index: torch.from_numpy(outputs[f"feature{index}"]) for index in self.feature_indices}
        with torch.inference_mode():
            start = perf_counter()
            if self.middle is None:
                outputs = forward_layers(self.tail, features[self.feature_indices[-1]], features, self.keep)
            else:
                f10 = self.parts.attention(10, features[9]) if self.parts else self.tail[0](features[9])
                middle_start = perf_counter()
                f16, f19, f21 = self.middle.run(f10, features[6], features[4])
                self.middle_ms = (perf_counter() - middle_start) * 1000
                if isinstance(self.middle, SplitNeck):
                    # Only the NPU calls belong to session/bridge. CPU fallback stays in tail.
                    self.middle_ms = self.middle.npu_ms
                self.session_ms += self.middle_ms
                if self.parts:
                    f22 = self.parts.attention(22, f21)
                    outputs = self.parts.head([f16, f19, f22], select=select)
                    self.session_ms += self.parts.native
                else:
                    f22 = self.tail[-2](f21)
                    outputs = self.tail[-1]([f16, f19, f22])
            self.tail_ms = (perf_counter() - start) * 1000 - self.middle_ms
            if self.parts:
                self.tail_ms -= self.parts.native
            return {name: output.numpy() for name, output in zip(self.tail_output_names, outputs, strict=True)
                    if output is not None}

    def predict_arrays(self, frame, *, confidence=None):
        """Return floating-point detections and masks in the supplied image coordinates."""
        start = perf_counter()
        boxed, *_ = letterbox(frame)
        pixels = np.ascontiguousarray(boxed[:, :, ::-1].transpose(2, 0, 1))
        prepared = perf_counter()
        # ByteTrack can request a lower threshold than the one used for display.
        threshold = self.confidence if confidence is None else confidence
        candidates = None
        if self.parts and self.parts.lazy_head:
            candidates = {}

            def select(stride, scores):
                result = candidate_cells(scores.numpy(), len(self.names), threshold, self.classes)
                candidates[stride] = result
                return bool(result[1].size)

            outputs = self.forward(pixels, select=select)
        else:
            outputs = self.forward(pixels)
        forward_time = perf_counter() - prepared
        if not self.inferred:
            engine = "NPU" if self.backend == "npu" else "NPU + CPU"
            logger.info("TH1520: выполнен первый проход %s (%s)", self.role, engine)
            self.inferred = True
        decode_start = perf_counter()
        results = decode(outputs, len(self.names), self.reg_max, self.mask_dim, threshold, self.classes,
                         candidates=candidates)
        height, width = frame.shape[:2]
        scale_boxes((SIZE, SIZE), results[:, :4], (height, width))
        decode_ms = (perf_counter() - decode_start) * 1000

        masks = None
        proto_time = mask_ms = 0.0
        before_proto = self.parts.native if self.parts else 0.
        if self.mask_dim and len(results):
            if self.proto is not None:
                # Generate prototype maps only after a spill candidate survived NMS.
                proto_started = perf_counter()
                with torch.inference_mode():
                    maps = [torch.from_numpy(outputs[name]) for name in self.proto_inputs]
                    proto = self.parts.prototypes(maps) if self.parts else self.proto(maps)
                proto_time = perf_counter() - proto_started
                forward_time += proto_time
            else:
                proto = torch.from_numpy(outputs["proto"])
            mask_start = perf_counter()
            masks = process_mask_native(
                proto[0], torch.from_numpy(results[:, 6:]),
                torch.from_numpy(results[:, :4]), (height, width),
            ).numpy() > 0
            visible = masks.any(axis=(1, 2))
            masks, results = masks[visible], results[visible]
            mask_ms = (perf_counter() - mask_start) * 1000
        middle_shl = self.middle.last_shl_ms if self.middle is not None else 0.0
        shl_ms = self.session.last_shl_ms + middle_shl
        proto_native = 0.
        if self.parts:
            proto_native = self.parts.native - before_proto
            shl_ms += self.parts.shl
        benchmark.record_npu_call(
            self.role, self.backend, shl_ms, 1000 * forward_time,
            bridge=self.session_ms + proto_native - shl_ms, tail=self.tail_ms, proto=1000 * proto_time - proto_native,
            **(self.parts.metrics() if self.parts else {}),
            middle=self.middle_ms, middle_shl=middle_shl,
            **(self.middle.times if isinstance(self.middle, SplitNeck) else {}),
            preprocess=1000 * (prepared - start), decode=decode_ms, mask=mask_ms,
        )
        benchmark.record_model({
            "preprocess": 1000 * (prepared - start),
            "inference": 1000 * forward_time,
            "postprocess": 1000 * max(0, perf_counter() - prepared - forward_time),
        })
        return results, masks

    def predict(self, frame):
        results, _ = self.predict_arrays(frame)
        return [Detection(int(cls), self.names[int(cls)], float(score), *map(int, (x1, y1, x2, y2)))
                for x1, y1, x2, y2, score, cls in results]

    def predict_boxes(self, frame, *, confidence=None):
        boxes, _ = self.predict_arrays(frame, confidence=confidence)
        return boxes

    def close(self):
        if self.parts:
            self.parts.close()
        if self.middle is not None:
            self.middle.close()
        self.session.close()
