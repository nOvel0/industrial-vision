"""Export YOLO26 11..21 and calibrate with feature maps, not RGB images."""

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch
from ultralytics import YOLO

from scripts.prepare_lichee_models import calibrate, forward_layers, split_channel_projections
from src.config import PROJECT_ROOT, load_config

INPUTS = (10, 6, 4)
OUTPUTS = (16, 19, 21)


class Middle(torch.nn.Module):
    def __init__(self, layers):
        super().__init__()
        self.layers = layers

    def forward(self, f10, f6, f4):
        saved = {10: f10, 6: f6, 4: f4}
        forward_layers(self.layers, f10, saved, {13, 16, 19, 21})
        return tuple(saved[i] for i in OUTPUTS)


@torch.no_grad()
def export(source, dest):
    meta = json.loads((source / "model.json").read_text())
    weights = PROJECT_ROOT / "models" / meta["weights"]
    if hashlib.sha256(weights.read_bytes()).hexdigest() != meta["sha256"]:
        raise ValueError(f"{weights}: checkpoint mismatch")
    layers = YOLO(str(weights)).model.eval().float().fuse(verbose=False).model
    if len(layers) != 24 or layers[22].f != -1 or layers[23].f != [16, 19, 22]:
        raise ValueError("Unsupported YOLO26 layout")
    reference = Middle(layers[11:22]).eval()
    model = deepcopy(reference)
    split_channel_projections(model)
    (dest / "calib").mkdir(parents=True, exist_ok=False)
    images = sorted((source / "calib").glob("*.png"))
    if len(images) < 3:
        raise ValueError("Missing calibration frames")
    inputs = [f"feature{i}" for i in INPUTS]
    outputs = [f"feature{i}" for i in OUTPUTS]
    path = dest / "model.onnx"
    error = 0.
    for index, file in enumerate(images):
        image = cv2.imread(str(file))
        if image.shape != (640, 640, 3):
            raise ValueError(file)
        x = torch.from_numpy(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)).permute(2, 0, 1)[None].contiguous().float() / 255
        saved = {}
        forward_layers(layers[:11], x, saved, set(INPUTS))
        features = tuple(saved[i] for i in INPUTS)
        expected = reference(*features)
        feed = {key: t.numpy() for key, t in zip(inputs, features, strict=True)}
        np.savez(dest / "calib" / f"{index}.npz", **feed)
        if index == 0:
            with (dest / "probe.bin").open("wb") as stream:
                for tensor in (*features, *expected):
                    tensor.numpy().astype("<f4", copy=False).tofile(stream)
            torch.onnx.export(model, features, str(path), opset_version=12, dynamo=False,
                              input_names=inputs, output_names=outputs)
            graph = onnx.load(path)
            graph.ir_version = 8
            onnx.checker.check_model(graph)
            forbidden = {n.op_type for n in graph.graph.node} & {"Slice", "Split", "MatMul", "Softmax"}
            if forbidden:
                raise ValueError(forbidden)
            onnx.save(graph, path)
            options = ort.SessionOptions()
            options.intra_op_num_threads = 2
            runner = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        for a, b in zip(expected, runner.run(outputs, feed), strict=True):
            np.testing.assert_allclose(a.numpy(), b, rtol=2e-4, atol=1e-4)
            error = max(error, float(np.abs(a.numpy() - b).max()))
    info = dict(weights=weights.name, sha256=meta["sha256"], backend="middle", inputs=inputs,
                input_shapes=[list(t.shape) for t in features], outputs=outputs,
                output_shapes=[list(t.shape) for t in expected], calibration=[p.name for p in images],
                fp32_max_error=error)
    (dest / "model.json").write_text(json.dumps(info, indent=2) + "\n")
    print(dest, info, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("runs/lichee/npu_board_v3"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--recalibrate-ppe", action="store_true", help="Export PPE with four crops per video")
    args = parser.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    if args.recalibrate_ppe:
        output = args.output or Path("runs/lichee/middle_ppe_v2")
        source = output / "ppe_inputs"
        source.mkdir(parents=True, exist_ok=False)
        (source / "model.json").write_bytes((args.source / "ppe/model.json").read_bytes())
        calibrate("ppe", source, argparse.Namespace(frames_per_video=4), load_config())
        export(source, output / "ppe")
    else:
        output = args.output or Path("runs/lichee/npu_middle")
        for role in ("detector", "ppe", "spill"):
            export(args.source / role, output / role)
