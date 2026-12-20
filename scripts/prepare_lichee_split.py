"""Export each half of the YOLO26 neck using the original iv4 FP32 calibration tensors."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from ultralytics import YOLO

from scripts.prepare_lichee_models import forward_layers, split_channel_projections
from src.config import PROJECT_ROOT

STAGES = {"11-16": ((10, 6, 4), (13, 16)), "17-21": ((16, 13, 10), (19, 21))}


class Section(torch.nn.Module):
    def __init__(self, layers, stage):
        super().__init__()
        self.indices, self.outputs = STAGES[stage]
        start, stop = map(int, stage.split("-"))
        self.layers = deepcopy(layers[start:stop+1])
        split_channel_projections(self)

    def forward(self, a, b, c):
        saved = dict(zip(self.indices, (a, b, c)))
        forward_layers(self.layers, a, saved, set(self.outputs))
        return tuple(saved[i] for i in self.outputs)


def export_stage(layers, stage, saved, path, meta):
    indices, outputs = STAGES[stage]
    path.mkdir(parents=True, exist_ok=False)
    (path / "calib").mkdir()
    model = Section(layers, stage).eval()
    args = tuple(saved[i] for i in indices)
    names = [f"feature{i}" for i in indices]
    out_names = [f"feature{i}" for i in outputs]
    file = path / "model.onnx"
    torch.onnx.export(model, args, str(file), input_names=names, output_names=out_names,
                      opset_version=12, dynamo=False)
    graph = onnx.load(file)
    graph.ir_version = 8
    onnx.checker.check_model(graph)
    forbidden = {n.op_type for n in graph.graph.node} & {"Slice", "Split", "MatMul", "Softmax"}
    if forbidden:
        raise ValueError(f"{stage}: {forbidden}")
    onnx.save(graph, file)
    with (path / "probe.bin").open("wb") as stream:
        for i in (*indices, *outputs):
            saved[i].numpy().astype("<f4", copy=False).tofile(stream)
    info = dict(weights=meta["weights"], sha256=meta["sha256"], calibration=meta["calibration"],
                backend=stage, inputs=names, outputs=out_names,
                input_shapes=[list(saved[i].shape) for i in indices],
                output_shapes=[list(saved[i].shape) for i in outputs])
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    return ort.InferenceSession(str(file), options, providers=["CPUExecutionProvider"]), info


@torch.inference_mode()
def prepare(source, dest):
    meta = json.loads((source / "model.json").read_text())
    weights = PROJECT_ROOT / "models" / meta["weights"]
    if hashlib.sha256(weights.read_bytes()).hexdigest() != meta["sha256"]:
        raise ValueError(f"{weights}: checkpoint mismatch")
    layers = YOLO(str(weights)).model.eval().float().fuse(verbose=False).model
    if len(layers) != 24 or layers[23].f != [16, 19, 22] or len(meta["calibration"]) < 3:
        raise ValueError("Unexpected model or missing calibration data")
    runners, infos, errors = {}, {}, {}
    for idx in range(len(meta["calibration"])):
        with np.load(source / "calib" / f"{idx}.npz") as data:
            saved = {i: torch.from_numpy(data[f"feature{i}"]) for i in (10, 6, 4)}
        # One unsplit, unmodified PyTorch pass is the reference for both graphs and the chain.
        forward_layers(layers[11:22], saved[10], saved, {13, 16, 19, 21})
        def check(name, values, ids):
            for value, key in zip(values, ids, strict=True):
                ref = saved[key].numpy()
                np.testing.assert_allclose(value, ref, rtol=2e-4, atol=1e-4, equal_nan=False)
                label = f"{name}/feature{key}"
                errors[label] = max(errors.get(label, 0.), float(np.abs(value-ref).max()))

        chain = dict(saved)
        for stage, (ids, outs) in STAGES.items():
            path = dest / stage
            if idx == 0:
                runners[stage], infos[stage] = export_stage(layers, stage, saved, path, meta)
            feed = {f"feature{i}": saved[i].numpy() for i in ids}
            np.savez(path / "calib" / f"{idx}.npz", **feed)
            result = runners[stage].run(infos[stage]["outputs"], feed)
            check(stage, result, outs)
            if stage == "17-21":
                result = runners[stage].run(infos[stage]["outputs"], {f"feature{i}": chain[i].numpy() for i in ids})
                check("chain", result, outs)
            chain.update({i: torch.from_numpy(x) for i, x in zip(outs, result, strict=True)})
    for stage, info in infos.items():
        info["fp32_max_error"] = max(v for k, v in errors.items() if k.startswith(stage))
        (dest / stage / "model.json").write_text(json.dumps(info, indent=2) + "\n")
    (dest / "errors.json").write_text(json.dumps(errors, indent=2) + "\n")
    print(dest, len(meta["calibration"]), errors, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT / "runs/lichee")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    for role, base in (("ppe", "middle_ppe_v2"), ("spill", "npu_middle")):
        prepare(args.root / base / role, (args.output or args.root / "npu_split") / role)
