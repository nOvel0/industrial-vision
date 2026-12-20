"""Calibrate small TH1520 graphs with actual intermediate tensors. Run from repository root."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
from threading import Lock

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch
from ultralytics import YOLO

from scripts.prepare_lichee_models import forward_layers, split_channel_projections, select_conv_channels
from src.config import PROJECT_ROOT
from src.inference.lichee_parts import units, refine, branch_units, more_units, PreAttention, psa, attention_cpu
from src.inference.lichee_npu import raw_outputs

LOCK = Lock()
WORK = PROJECT_ROOT / 'runs/lichee'


def compile_hhb(folder, info):
    inputs = ';'.join(info["inputs"])
    shapes = ';'.join(' '.join(map(str, s)) for s in info['input_shapes'])
    outputs = ';'.join(info["outputs"])
    with (folder / 'hhb.log').open('w') as stream:
        subprocess.run(["sh", "deploy/lichee/compile_parts.sh", str(folder), inputs, shapes, outputs],
                       check=True, stdout=stream, stderr=subprocess.STDOUT)
    c = (folder / 'hhb_out/model.c').read_text()
    if ('CSINN_RM_NPU_GRAPH' not in c or 'CSINN_QUANT_INT8_ASYM' not in c
            or 'CSINN_RM_CPU_BASE_HYBRID' in c):
        raise ValueError("Not a native TH1520 INT8 graph")


def export(unit, samples, folder, meta, compile):
    unit = deepcopy(unit).eval()
    if isinstance(unit, PreAttention):
        unit.left = select_conv_channels(unit.cv1, list(range(128)))
        unit.right = select_conv_channels(unit.cv1, list(range(128, 256)))
    split_channel_projections(unit)
    folder.mkdir(parents=True, exist_ok=False)
    args, expected = samples[0]
    ins = [f"feature{i}" for i in range(len(args))]
    outs = [f"result{i}" for i in range(len(expected))]
    file = folder / "model.onnx"
    with LOCK:
        torch.onnx.export(unit, args, str(file), input_names=ins, output_names=outs,
                          opset_version=12, dynamo=False)
    graph = onnx.load(file)
    graph.ir_version = 8
    onnx.checker.check_model(graph)
    onnx.save(graph, file)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    run = ort.InferenceSession(str(file), options, providers=["CPUExecutionProvider"])
    errors = [0.] * len(outs)
    with (folder / "probe.bin").open("wb") as stream:
        for t in (*args, *expected):
            t.numpy().astype('<f4', copy=False).tofile(stream)
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        calib = Path(temp) / 'calib'
        calib.mkdir()
        for i, (xs, refs) in enumerate(samples):
            feed = {k: v.numpy() for k, v in zip(ins, xs, strict=True)}
            np.savez(calib / f'{i}.npz', **feed)
            for j, (actual, ref) in enumerate(zip(run.run(outs, feed), refs, strict=True)):
                np.testing.assert_allclose(actual, ref.numpy(), rtol=2e-4, atol=1e-4, equal_nan=False)
                errors[j] = max(errors[j], float(np.abs(actual-ref.numpy()).max()))
        info = dict(weights=meta['weights'], sha256=meta['sha256'], calibration=meta['calibration'],
                    backend=folder.name, role=folder.parent.name, inputs=ins, outputs=outs,
                    input_shapes=[list(x.shape) for x in args], output_shapes=[list(x.shape) for x in expected],
                    fp32_errors=errors, ops=sorted({n.op_type for n in graph.graph.node}))
        (folder / 'model.json').write_text(json.dumps(info, indent=2)+'\n')
        print(folder, len(samples), errors, info['ops'], flush=True)
        if compile:
            shutil.copyfile(file, Path(temp) / 'model.onnx')
            try:
                compile_hhb(Path(temp), info)
                out = folder / 'hhb_out'
                out.mkdir()
                for name in ('hhb.bm', 'io.h', 'io.c', 'model.c', 'model.params'):
                    shutil.copyfile(Path(temp)/'hhb_out'/name, out/name)
            finally:
                shutil.copyfile(Path(temp)/'hhb.log', folder/'hhb.log')


@torch.no_grad()
def prepare(role, args):
    source = WORK / ('middle_ppe_v2' if role == 'ppe' else 'npu_middle') / role
    meta = json.loads((source / 'model.json').read_text())
    weights = PROJECT_ROOT/'models'/meta['weights']
    if hashlib.sha256(weights.read_bytes()).hexdigest() != meta['sha256']:
        raise ValueError(weights)
    layers = YOLO(str(weights)).model.eval().float().fuse(verbose=False).model
    assert len(layers) == 24 and layers[-1].f == [16,19,22] and not layers[-1].end2end
    blocks = units(layers[10:], role)
    blocks.update(branch_units(layers[10:], role))
    blocks.update(more_units(layers[10:], role))
    from scripts.probe_lichee_attention import AttentionProduct
    blocks.update(pool10=AttentionProduct('pool'), pool22=AttentionProduct('pool'))
    if args.v7:
        blocks = dict(pool10=AttentionProduct('cascade'), pool22=AttentionProduct('cascade'))
        if role == 'ppe':
            blocks.update(down17=layers[17], block19=layers[19], down20=layers[20])
    samples = {k: [] for k in blocks if not args.only or k in args.only}
    for idx, name in enumerate(meta['calibration']):
        with np.load(source/'calib'/f'{idx}.npz') as data:
            saved = {i: torch.from_numpy(data[f'feature{i}']) for i in (10,6,4)}
        rgb = WORK / ('middle_ppe_calib' if role == 'ppe' else f'npu_board_v3/{role}') / 'calib' / name
        frame = cv2.cvtColor(cv2.imread(str(rgb)), cv2.COLOR_BGR2RGB)
        early = {}
        forward_layers(layers[:11], torch.from_numpy(frame).permute(2,0,1)[None].contiguous().float()/255, early, {4,6,9,10})
        torch.testing.assert_close(saved[10], early[10], atol=1e-4, rtol=2e-4)
        saved[9] = early[9]
        forward_layers(layers[11:23], saved[10], saved, {12,13,15,16,17,18,19,20,21,22})
        features = tuple(saved[i] for i in (16,19,22))
        expected = raw_outputs(layers[-1], features)
        for key in samples:
            if key.startswith(('cls','box','mask')):
                prefix = key.rstrip('0123456789')
                i = (8,16,32).index(int(key[len(prefix):]))
                n = 3 if role == 'spill' else 2
                j = ('box','cls','mask').index(prefix)
                item = (features[i],), (expected[n*i+j],)
            elif key in ('core','proto'):
                item = (features if key == 'proto' else (refine(layers[-1].proto, features),)), (expected[-1],)
            elif key in ('neck13','neck16','down17','block19','down20'):
                i = int(key[-2:])
                item = (saved[i-1],), (saved[i],)
            elif key == 'neck20':
                item = (saved[16], saved[13]), (saved[19], saved[20])
            elif key.startswith(('start','pre','post','pool')):
                i = int(key[-2:])
                residual = psa(layers[i], i)
                before = PreAttention(layers[i], i)(saved[i-1])
                projected = before[-1]
                shortcut, state = before[0].chunk(2, 1) if i == 10 else before[:2]
                if key.startswith('pool'):
                    if idx < 3:
                        for head in projected.view(2,128,400):
                            q,k,v = head.split((32,32,64))
                            inputs = q[None,:,:,None]*residual.attn.scale, k[None,:,None,:], v[None,:,None,:]
                            samples[key].append((inputs, (AttentionProduct('matmul')(*inputs),)))
                    continue
                mixed = state + residual.attn(state)
                torch.testing.assert_close(attention_cpu(residual, state, projected), mixed, atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(blocks[f'post{i}'](mixed, shortcut), saved[i], atol=1e-5, rtol=1e-5)
                item = ((saved[i-1],), before) if key.startswith(("start", "pre")) else ((mixed, shortcut), (saved[i],))
            else:
                raise ValueError(key)
            samples[key].append(item)
    failed = []

    def build(pair):
        key, items = pair
        dest = args.output/role/key
        try:
            info = meta
            if key.startswith('pool'):
                info = dict(meta, calibration=[f'{n}:head{i}' for n in meta['calibration'][:3] for i in range(2)])
            export(blocks[key], items, dest, info, args.compile)
        except subprocess.CalledProcessError:
            print("HHB failed", dest, flush=True)
            failed.append(str(dest))

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(build, samples.items()))
    return failed


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--v7', action='store_true')
    parser.add_argument('--jobs', type=int, default=1)
    parser.add_argument('--roles', nargs='+', default=['spill','ppe','detector'])
    parser.add_argument('--only', nargs='+')
    parser.add_argument('--output', type=Path, default=WORK/'npu_parts')
    parser.add_argument('--compile', action='store_true')
    options = parser.parse_args()
    if options.v7 and options.output == WORK / 'npu_parts':
        options.output = WORK / 'npu_v7'
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    failures = [d for role in options.roles for d in prepare(role, options)]
    if failures:
        raise SystemExit(failures)
