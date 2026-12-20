"""Export the four configured checkpoints and representative RGB inputs for HHB."""

import argparse
from copy import deepcopy
from functools import partial
import hashlib
import json
from pathlib import Path
from types import MethodType

import cv2
import numpy as np
import onnx
import torch
from ultralytics import YOLO
from ultralytics.nn.modules.block import Attention, C2f, C2PSA

from src.inference.lichee_npu import (
    SIZE, STRIDES, forward_layers, letterbox, output_specs, raw_outputs,
)
from src.main import PROJECT_ROOT, load_config
from src.zones.geometry import polygon_to_pixels


CALIBRATION = {
    "detector": ("ppe1.mp4", "ppe2.mp4", "test2.mp4", "test3.mp4", "track2.mp4"),
    "ppe": ("ppe1.mp4", "ppe2.mp4", "ppe_neg.mp4", "track2.mp4", "test3.mp4"),
    "fire_smoke": ("fire2.mp4", "fire3.mp4", "negative_fire.mp4", "negative_smoke.mp4", "test2.mp4"),
    "spill": ("spill2.mp4", "spill3.mp4", "spillT.mp4", "spill_oil.webm", "test2.mp4", "test3.mp4"),
}


class Backbone(torch.nn.Module):
    def __init__(self, layers, indices):
        super().__init__()
        self.layers = layers
        self.indices = indices
        self.keep = set(indices)

    def forward(self, image):
        features = {}
        forward_layers(self.layers, image, features, self.keep)
        return tuple(features[index] for index in self.indices)


def select_conv_channels(projection, indices):
    """Keep the original fused filters and activation for selected output channels."""
    conv = projection.conv
    if conv.groups != 1 or conv.bias is None or hasattr(projection, "bn"):
        raise ValueError("Expected a fused, ungrouped projection")
    branch = deepcopy(projection)
    branch.conv.out_channels = len(indices)
    branch.conv.weight = torch.nn.Parameter(conv.weight.detach()[indices].clone())
    branch.conv.bias = torch.nn.Parameter(conv.bias.detach()[indices].clone())
    return branch


def forward_c2f_branches(block, image):
    features = [block.first(image), block.second(image)]
    features.extend(layer(features[-1]) for layer in block.m)
    return block.cv2(torch.cat(features, dim=1))


def forward_c2psa_branches(block, image):
    return block.cv2(torch.cat((block.first(image), block.m(block.second(image))), dim=1))


def forward_attention_branches(block, image):
    batch, channels, height, width = image.shape
    tokens = height * width
    query = block.query(image).reshape(batch, block.num_heads, block.key_dim, tokens)
    key = block.key(image).reshape(batch, block.num_heads, block.key_dim, tokens)
    value = block.value(image).reshape(batch, block.num_heads, block.head_dim, tokens)
    attention = ((query * block.scale).transpose(-2, -1) @ key).softmax(dim=-1)
    output = (value @ attention.transpose(-2, -1)).reshape(batch, channels, height, width)
    return block.proj(output + block.pe(value.reshape(batch, channels, height, width)))


def split_channel_projections(model):
    """Express channel splits as independent convolutions for the TH1520 exporter."""
    for block in list(model.modules()):
        if isinstance(block, (C2f, C2PSA)):
            if block.cv1.conv.out_channels != 2 * block.c:
                raise ValueError("Unexpected projection size")
            block.first = select_conv_channels(block.cv1, list(range(block.c)))
            block.second = select_conv_channels(block.cv1, list(range(block.c, 2 * block.c)))
            forward = forward_c2psa_branches if isinstance(block, C2PSA) else forward_c2f_branches
            block.forward = MethodType(forward, block)
        elif isinstance(block, Attention):
            channels_per_head = 2 * block.key_dim + block.head_dim
            if block.qkv.conv.out_channels != channels_per_head * block.num_heads:
                raise ValueError("Unexpected QKV projection size")
            for name, start, end in (("query", 0, block.key_dim),
                                     ("key", block.key_dim, 2 * block.key_dim),
                                     ("value", 2 * block.key_dim, channels_per_head)):
                indices = [head * channels_per_head + index
                           for head in range(block.num_heads) for index in range(start, end)]
                setattr(block, name, select_conv_channels(block.qkv, indices))
            block.forward = MethodType(forward_attention_branches, block)


def export(weights, destination, backbone_only, split_projections=False, cpu_proto=False):
    yolo = YOLO(str(weights))
    model = yolo.model.eval().float().fuse(verbose=False)
    head = model.model[-1]
    if head.end2end or tuple(head.stride.tolist()) != STRIDES:
        raise ValueError(f"{weights}: expected the active one-to-many head with strides {STRIDES}")
    mask_dim = int(head.nm) if yolo.task == "segment" else 0
    if mask_dim not in (0, 32) or head.reg_max not in (1, 16):
        raise ValueError(f"{weights}: unsupported head")
    extra = {"backend": "hybrid" if head.reg_max == 1 else "npu"}
    image = torch.zeros((1, 3, SIZE, SIZE))
    specs = output_specs(len(yolo.names), head.reg_max, mask_dim)
    if head.reg_max == 1 and backbone_only:
        # TH1520 rejects BatchMatMul in the two Attention blocks of these checkpoints.
        # Retain exactly the tensors used by the remaining layers after the first cut.
        layers = model.model
        tail_start = next(layer.i for layer in layers
                          if any(type(part).__name__ == "Attention" for part in layer.modules()))
        references = (index for layer in layers[tail_start:]
                      for index in ([layer.f] if isinstance(layer.f, int) else layer.f))
        indices = sorted({tail_start - 1, *(index for index in references if 0 <= index < tail_start)})
        if any(index != -1 and index < 0 for layer in layers
               for index in ([layer.f] if isinstance(layer.f, int) else layer.f)):
            raise ValueError(f"{weights}: unsupported relative skip connection")
        model = Backbone(layers[:tail_start], indices)
        with torch.inference_mode():
            shapes = [tuple(feature.shape) for feature in model(image)]
        specs = [(f"feature{index}", shape) for index, shape in zip(indices, shapes, strict=True)]
        extra = {
            "backend": "backbone",
            "tail_start": tail_start,
            "features": [{"index": index, "shape": shape} for index, shape in zip(indices, shapes, strict=True)],
        }
    else:
        if split_projections and head.reg_max == 1:
            split_channel_projections(model)
            extra["split_projections"] = True
        if cpu_proto and mask_dim:
            if type(head.proto).__name__ != "Proto26":
                raise ValueError(f"{weights}: CPU prototype mode expects a Proto26 head")
            proto_specs = [
                (f"proto_feature{stride}", (1, branch[0].conv.in_channels, SIZE // stride, SIZE // stride))
                for stride, branch in zip(STRIDES, head.one2many["box_head"], strict=True)
            ]
            specs = [spec for spec in specs if spec[0] != "proto"] + proto_specs
            extra["cpu_proto_features"] = [{"name": name, "shape": shape} for name, shape in proto_specs]
        head.forward = MethodType(partial(raw_outputs, proto_features=cpu_proto and bool(mask_dim)), head)
    onnx_path = destination / "model.onnx"
    with torch.inference_mode():
        torch.onnx.export(
            model, image, str(onnx_path), opset_version=12,
            input_names=["images"], output_names=[name for name, _ in specs], dynamo=False,
        )

    graph = onnx.load(onnx_path)
    graph.ir_version = 8
    for output, (name, shape) in zip(graph.graph.output, specs, strict=True):
        if output.name != name or tuple(dim.dim_value for dim in output.type.tensor_type.shape.dim) != shape:
            raise ValueError(f"Unexpected ONNX output {output.name}, expected {name}: {shape}")
    onnx.checker.check_model(graph)
    onnx.save(graph, onnx_path)
    return {
        "weights": weights.name,
        "sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
        "names": yolo.names,
        "reg_max": int(head.reg_max),
        "mask_dim": mask_dim,
        "outputs": [name for name, _ in specs],
        "input_size": SIZE,
        **extra,
    }


def samples(video, count):
    capture = cv2.VideoCapture(str(video))
    try:
        if not capture.isOpened():
            raise ValueError(f"Cannot open {video}")
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        # WEBM and streamed sources can omit the frame count.
        if total > 0:
            for fraction in np.linspace(.2, .8, count) if count > 1 else [.5]:
                number = int(total * fraction)
                capture.set(cv2.CAP_PROP_POS_FRAMES, number)
                ok, frame = capture.read()
                if ok:
                    yield number, frame
        else:
            for number in range(1, count * 30 + 1):
                ok, frame = capture.read()
                if not ok:
                    break
                if number == 1 or number % 30 == 0:
                    yield number, frame
    finally:
        capture.release()


def masked_crop(frame, polygon):
    if polygon is None:
        return frame
    height, width = frame.shape[:2]
    contour = np.array(polygon_to_pixels(polygon, width, height), dtype=np.int32)
    x, y, w, h = cv2.boundingRect(contour)
    region = frame[y:y+h, x:x+w]
    mask = np.zeros(region.shape[:2], np.uint8)
    cv2.fillPoly(mask, [contour - (x, y)], 255)
    return cv2.bitwise_and(region, region, mask=mask)


def ppe_crop(detector, frame, config):
    boxes = detector.predict(frame, classes=[0], conf=config["models"]["confidence"],
                             imgsz=SIZE, device="cpu", verbose=False)[0].boxes.data.cpu().numpy()
    height, width = frame.shape[:2]
    for x1, y1, x2, y2, *_ in sorted(boxes, key=lambda row: row[4], reverse=True):
        x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))
        if y2 - y1 >= config["ppe"]["min_person_height"]:
            pad = int((y2 - y1) * .10)
            return frame[max(0, y1 - pad):min(height, y2 + pad),
                         max(0, x1 - pad):min(width, x2 + pad)]
    return None


def calibrate(role, destination, options, config):
    sources = []
    person_model = YOLO(str(PROJECT_ROOT / config["models"]["detector_path"])) if role == "ppe" else None
    calibration = destination / "calib"
    calibration.mkdir(exist_ok=True)
    for name in CALIBRATION[role]:
        video = PROJECT_ROOT / "data" / name
        saved = 0
        # Reach past unusable frames (e.g. no person large enough for a PPE crop).
        candidates = max(5, options.frames_per_video) if person_model else options.frames_per_video
        for number, frame in samples(video, candidates):
            if person_model is not None:
                frame = ppe_crop(person_model, frame, config)
                if frame is None:
                    continue
            elif role in ("fire_smoke", "spill"):
                frame = masked_crop(frame, config[role].get("polygon"))
            filename = f"{video.stem}_{number:06d}.png"
            if not cv2.imwrite(str(calibration / filename), letterbox(frame)[0]):
                raise OSError(f"Cannot save {filename}")
            sources.append({"video": name, "frame": number, "image": filename})
            saved += 1
            if saved == options.frames_per_video:
                break
        if saved == 0:
            print(f"{role}: no usable calibration frames in {name}")
    if len(sources) < 3:
        raise ValueError(f"{role}: insufficient calibration inputs")
    return sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", choices=CALIBRATION, action="append")
    parser.add_argument("--frames-per-video", type=int, default=1)
    parser.add_argument("--backbone-only", action="store_true",
                        help="Split the three YOLO26 models before attention as a fallback for older SHL")
    parser.add_argument("--split-projections", action="store_true",
                        help="Remove channel slice operations from the full YOLO26 graphs")
    parser.add_argument("--cpu-proto", action="store_true",
                        help="Export spill mask coefficients and leave mask prototypes on the CPU")
    args = parser.parse_args()
    if args.frames_per_video < 1:
        parser.error("--frames-per-video must be positive")
    if args.backbone_only and (args.split_projections or args.cpu_proto):
        parser.error("--split-projections and --cpu-proto apply to full graphs")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    config = load_config()
    for role in args.model or CALIBRATION:
        settings = config["models"] if role == "detector" else config[role]
        weights = PROJECT_ROOT / settings["detector_path" if role == "detector" else "model_path"]
        destination = args.output / role
        destination.mkdir(parents=True, exist_ok=False)
        metadata = export(weights, destination, args.backbone_only, args.split_projections, args.cpu_proto)
        metadata["calibration"] = calibrate(role, destination, args, config)
        (destination / "model.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
        print(f"{role}: {destination}, {len(metadata['calibration'])} calibration images", flush=True)


if __name__ == "__main__":
    main()
