"""Small independent inference units for the installed iv5 checkpoints."""
from time import perf_counter

import torch
from torch import nn


class Prototypes(nn.Module):
    def __init__(self, proto):
        super().__init__()
        self.proto = proto

    def forward(self, a, b, c):
        return self.proto([a, b, c])


def refine(proto, inputs):
    x = inputs[0]
    for i, block in enumerate(proto.feat_refine):
        x = x + nn.functional.interpolate(block(inputs[i+1]), scale_factor=2 ** (i+1), mode="nearest")
    return x


def proto_core(proto):
    return nn.Sequential(proto.feat_fuse, proto.cv1, proto.upsample, proto.cv2, proto.cv3)


def units(tail, role):
    head = tail[-1]
    result = {}
    if role == "spill":
        result.update(proto=Prototypes(head.proto), core=proto_core(head.proto))
    return result


def branch_units(tail, role):
    head = tail[-1].one2many
    result = {}
    for i, stride in enumerate((8, 16, 32)):
        result[f'box{stride}'] = head['box_head'][i]
        result[f'cls{stride}'] = nn.Sequential(head['cls_head'][i], nn.Sigmoid())
        if role == 'spill':
            result[f'mask{stride}'] = head['mask_head'][i]
    return result


class PreAttention(nn.Module):
    """Emit the skip path, PSA residual and QKV, preserving the original head layout."""
    def __init__(self, layer, index):
        super().__init__()
        self.cv1 = layer.cv1
        self.bottleneck = layer.m[0][0] if index == 22 else None
        self.qkv = psa(layer, index).attn.qkv

    def forward(self, x):
        if hasattr(self, "left"):
            a, b = self.left(x), self.right(x)
        else:
            a, b = self.cv1(x).chunk(2, 1)
        if self.bottleneck is None:
            shortcut, state = a, b
        else:
            shortcut, state = torch.cat((a, b), 1), self.bottleneck(b)
        if self.bottleneck is None:
            # Both outputs now share the right projection. HHB prunes disconnected outputs.
            return torch.cat((shortcut, state), 1), self.qkv(state)
        return shortcut, state, self.qkv(state)


class PostAttention(nn.Module):
    def __init__(self, layer, index):
        super().__init__()
        self.ffn = psa(layer, index).ffn
        self.cv2 = layer.cv2

    def forward(self, state, shortcut):
        out = state + self.ffn(state)
        return self.cv2(torch.cat((shortcut, out), 1))


def psa(layer, index):
    return layer.m[0] if index == 10 else layer.m[0][1]


def attention_cpu(module, state, projected):
    att = module.attn
    b, c, h, w = state.shape
    q, k, v = projected.reshape(b, att.num_heads, -1, h*w).split(
        [att.key_dim, att.key_dim, att.head_dim], dim=2)
    weights = ((q * att.scale).transpose(-2, -1) @ k).softmax(dim=-1)
    attended = (v @ weights.transpose(-2, -1)).reshape(b, c, h, w)
    return state + att.proj(attended + att.pe(v.reshape_as(state)))


class LowerNeck(nn.Module):
    def __init__(self, tail):
        super().__init__()
        self.down, self.block, self.out = tail[7], tail[9], tail[10]

    def forward(self, f16, f13):
        f19 = self.block(torch.cat((self.down(f16), f13), 1))
        return f19, self.out(f19)


def more_units(tail, role):
    parts = {}
    if role != "detector":
        parts.update(neck13=tail[3], neck16=tail[6])
    if role == "ppe":
        parts['neck20'] = LowerNeck(tail)
    for i in (10, 22):
        layer = tail[i-10]
        if not psa(layer, i).add:
            raise ValueError('Expected residual PSA')
        parts['start10' if i == 10 else 'pre22'] = PreAttention(layer, i)
        parts[f'post{i}'] = PostAttention(layer, i)
    return parts


PPE_PARTS = ("down17", "block19", "down20")


def selected(mode, role, name):
    """Comma-separated groups or exact names, with optional per-model exclusions."""
    tags = {"all", name, role + "." + name}
    if name in PPE_PARTS:
        tags = {name, role + "." + name, "v7"}
    elif name.startswith("pool"):
        tags.add("pool")
    else:
        tags.update(("fast", role))
        if name.startswith(("box", "cls", "mask")):
            tags.add("head")
        elif name.startswith("neck"):
            tags.add("neck")
        elif name in ("proto", "core"):
            tags.add("proto")
        else:
            tags.add("attention")
    include = set(mode.split(","))
    return bool(tags & include) and not any("-" + tag in include for tag in tags | {role})


class PartRunner:
    """Optional native sections. A failed call is recomputed from its original inputs."""
    def __init__(self, path, sha, tail, mode, factory):
        self.role = path.name
        self.lazy_head = "lazy" in mode.split(",")
        self.tail = tail
        self.blocks = units(tail, self.role)
        self.blocks.update(branch_units(tail, self.role))
        self.blocks.update(more_units(tail, self.role))
        v7 = 'v7' in mode.split(',')
        if v7 and self.role == "ppe":
            self.blocks.pop("neck20")
            self.blocks.update(down17=tail[7], block19=tail[9], down20=tail[10])
        self.sessions = {}
        self.requested = []
        for name in (*self.blocks, 'pool10', 'pool22'):
            if not selected(mode, self.role, name):
                continue
            self.requested.append(name)
            try:
                directory = path
                if v7 and (name in PPE_PARTS or name.startswith("pool")):
                    directory = path.parent.parent / "npu_v7" / self.role
                self.sessions[name] = factory(directory / name, sha, name)
            except (OSError, ValueError, RuntimeError, KeyError, AttributeError, TypeError) as exc:
                print(self.role, name, 'CPU', exc, flush=True)
        print(self.role, "iv6 NPU", list(self.sessions), flush=True)
        self.reset()

    def reset(self):
        self.times = {name: 0 for name in self.requested}
        self.hits = self.times.copy()
        self.shl = 0.
        self.native = 0.

    def metrics(self):
        return {**{f'part_{k}': v for k, v in self.times.items()},
                **{f'part_{k}_on_npu': v for k, v in self.hits.items()}}

    def try_native(self, name, *inputs):
        session = self.sessions.get(name)
        if session is None:
            return None
        start = perf_counter()
        try:
            values = session.run(*inputs)
            self.shl += session.last_shl_ms
            self.hits[name] += 1
            return values
        except (RuntimeError, ValueError, OSError) as exc:
            print(self.role, name, 'NPU -> CPU', exc, flush=True)
            self.sessions.pop(name).close()
            return None
        finally:
            elapsed = (perf_counter() - start) * 1000
            self.times[name] += elapsed
            self.native += elapsed

    def call(self, name, *inputs):
        output = self.try_native(name, *inputs)
        if output is None:
            return self.blocks[name](*inputs)
        return output[0] if len(output) == 1 else output

    def head(self, features, *, select=None):
        """Only skip independent branches whose outputs decode would never read."""
        out = []
        for stride, feature in zip((8, 16, 32), features, strict=True):
            if select is None:
                # Preserve iv7 execution order for the reference run and raw forward.
                for prefix in ('box', 'cls', 'mask') if self.role == 'spill' else ('box', 'cls'):
                    out.append(self.call(prefix + str(stride), feature))
                continue
            scores = self.call(f"cls{stride}", feature)
            needed = select(stride, scores)
            out.extend((self.call(f"box{stride}", feature) if needed else None, scores))
            if self.role == "spill":
                out.append(self.call(f"mask{stride}", feature) if needed else None)
        if self.role == 'spill':
            # Prototypes require all three features, even when only one scale fires.
            out.extend(features)
        return tuple(out)

    def prototypes(self, features):
        result = self.try_native('proto', *features)
        if result is not None:
            return result[0]
        if 'core' in self.sessions:
            return self.call('core', refine(self.tail[-1].proto, features))
        return self.tail[-1].proto(features)

    def neck(self, stage, saved):
        if stage == '11-16':
            saved[13] = self.call('neck13', torch.cat((self.tail[1](saved[10]), saved[6]), 1))
            saved[16] = self.call('neck16', torch.cat((self.tail[4](saved[13]), saved[4]), 1))
        else:
            if "down17" in self.blocks:
                f17 = self.call("down17", saved[16])
                saved[19] = self.call("block19", torch.cat((f17, saved[13]), 1))
                f20 = self.call("down20", saved[19])
            else:
                saved[19], f20 = self.call("neck20", saved[16], saved[13])
            saved[21] = torch.cat((f20, saved[10]), 1)

    def attention(self, index, x):
        layer = self.tail[index-10]
        start = 'start10' if index == 10 else 'pre22'
        pool, post = f'pool{index}', f'post{index}'
        if not any(k in self.sessions for k in (start, pool, post)):
            return layer(x)
        before = self.call(start, x)
        shortcut, state = before[0].chunk(2, 1) if index == 10 else before[:2]
        projected = before[-1]
        module = psa(layer, index)
        mixed = None
        if pool in self.sessions:
            att = module.attn
            values, outputs = [], []
            for part in projected.reshape(2, 128, 400):
                q, k, v = part.split((32,32,64))
                result = self.try_native(pool, q[None,:,:,None]*att.scale, k[None,:,None,:], v[None,:,None,:])
                if result is None:
                    break
                values.append(v)
                # The next SHL invocation reuses the same output buffer.
                outputs.append(result[0].clone())
            if len(outputs) == 2:
                mixed = state + att.proj(torch.cat(outputs, 1).reshape_as(state)
                                         + att.pe(torch.cat(values, 0).reshape_as(state)))
        if mixed is None:
            mixed = attention_cpu(module, state, projected)
        return self.call(post, mixed, shortcut)

    def close(self):
        for session in self.sessions.values():
            session.close()
