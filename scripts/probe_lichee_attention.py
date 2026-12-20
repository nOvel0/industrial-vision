"""Check equivalent attention formulations on one actual YOLO26 head, without changing weights."""
import argparse
import torch
from torch import nn


class AttentionProduct(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.register_buffer("ones", torch.ones(1, 32, 1, 1))

    def forward(self, q, k, v):
        if self.mode == "matmul":
            weights = (q.squeeze(-1).transpose(1, 2) @ k.squeeze(2)).softmax(-1)
            return (v.squeeze(2) @ weights.transpose(1, 2)).unsqueeze(-1)
        products = q * k
        if self.mode == "sum":
            weights = products.sum(1, keepdim=True).softmax(-1)
            return (weights * v).sum(-1, keepdim=True)
        weights = nn.functional.conv2d(products, self.ones).softmax(-1)
        if self.mode == "cascade":
            # 400 -> 40 -> 4 -> 1. TH1520 accepts pool widths up to 16.
            x = weights * v
            for width in (10, 10, 4):
                x = nn.functional.avg_pool2d(x, (1, width))
            return x * 400
        return nn.functional.avg_pool2d(weights * v, (1, 400)) * 400


@torch.no_grad()
def probe(compile):
    import json
    import numpy as np
    from scripts.prepare_lichee_parts import WORK, export
    # start10 stores the QKV projection last.
    base = WORK/'npu_parts/spill/start10'
    meta = json.loads((base/'model.json').read_text())
    projected = torch.from_numpy(np.fromfile(base/'probe.bin', dtype='<f4')[-256*400:])
    projected = projected.view(2, 128, 400)
    samples = []
    for head in projected:
        q, k, v = head.split((32,32,64))
        args = (q[None,:,:,None] * (32 ** -.5), k[None,:,None,:], v[None,:,None,:])
        samples.append((args, (AttentionProduct("matmul")(*args),)))
    meta["calibration"] = [meta["calibration"][0]] * 2
    for mode in ('matmul', 'sum', 'pool'):
        import subprocess
        try:
            export(AttentionProduct(mode), samples, WORK/'attention_probe'/'spill'/mode, meta, compile)
        except subprocess.CalledProcessError:
            print("Rejected", mode)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compile', action='store_true')
    torch.set_num_threads(2)
    probe(parser.parse_args().compile)
