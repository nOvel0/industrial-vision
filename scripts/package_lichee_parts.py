"""Check the actual TH1520 interfaces and build the optional update over iv5."""
from hashlib import sha256
import json
from math import prod
from pathlib import Path
import re
import struct
import tarfile

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "runs/lichee/npu_parts"
FILES = (
    "src/capture/cameras.py", "src/gui.py",
    "src/main.py", "src/inference/lichee_npu.py", "src/inference/lichee_parts.py",
    "src/monitoring/benchmark.py", "scripts/run_lichee.py", "scripts/compare_lichee.py",
    "deploy/lichee/run_board.sh", "deploy/lichee/install_middle.sh",
    "deploy/lichee/middle.c", "docs/lichee_parts.md",
)


def candidates():
    roles = ("spill", "ppe", "detector")
    for role in roles:
        for stride in (8, 16, 32):
            for branch in ("box", "cls", "mask") if role == "spill" else ("box", "cls"):
                yield f"{role}/{branch}{stride}"
        if role == "spill":
            yield "spill/proto"
            yield "spill/core"
        if role != "detector":
            yield role + "/neck13"
            yield role + "/neck16"
        if role == "ppe":
            yield "ppe/neck20"
        for key in ("start10", "post10", "pre22", "post22"):
            yield role + "/" + key
    for role in roles:
        yield role + "/pool10"
        yield role + "/pool22"


def verify(folder):
    raw = (folder / "model.json").read_bytes()
    meta = json.loads(raw)
    graph = (folder / "hhb_out/model.c").read_text()
    shapes = meta["input_shapes"] + meta["output_shapes"]
    if (meta["backend"] != folder.name or meta["role"] != folder.parent.name
            or meta["sha256"] != sha256((ROOT / "models" / meta["weights"]).read_bytes()).hexdigest()
            or "CSINN_RM_NPU_GRAPH" not in graph or "CSINN_QUANT_INT8_ASYM" not in graph
            or "CSINN_RM_CPU_BASE_HYBRID" in graph
            or (folder / "probe.bin").stat().st_size != 4 * sum(map(prod, shapes))):
        raise ValueError(f"Check weights, HHB mode and probe for {folder}")
    params = (folder / "hhb_out/model.params").read_bytes()
    header = []
    for kind in ("input", "output"):
        ports = re.findall(rf"csinn_set_{kind}\((\d+), (\w+), sess\)", graph)
        specs = meta[kind + "_shapes"]
        if not 1 <= len(ports) == len(specs) <= 3:
            raise ValueError(f"{folder} {ports}")
        for i, ((idx, var), shape) in enumerate(zip(ports, specs)):
            name = meta[kind + "s"][i]
            dims = [int(x) for x in re.findall(rf"\b{var}->dim\[\d+\] = (\d+);", graph)]
            if (int(idx) != i or len(shape) != 4 or shape[0] != 1 or dims != shape
                    or not re.search(rf'\b{var}->name = "[^"]*?{name}@@', graph)
                    or f"{var}->layout = CSINN_LAYOUT_NCHW;" not in graph
                    or f"{var}->dtype = CSINN_DTYPE_INT8;" not in graph):
                raise ValueError(f"{folder} {name} {var} {dims} != {shape}")
            qinfo = re.search(rf"memcpy\({var}->qinfo, params_base \+ (\d+)", graph)
            if not qinfo:
                raise ValueError(f"{folder} has no quantization for {name}")
            zero, scale = struct.unpack_from("<if", params, int(qinfo[1]))
            if not (-128 <= zero <= 127 and 0 < scale < float("inf")):
                raise ValueError(f"{folder} invalid INT8 scale or offset for {name}")
        values = ", ".join("{" + ",".join(map(str, s)) + "}" for s in specs)
        header.append(f"static const int {kind}s[][4] = {{{values}}};")
    header.append("int middle_stage(void) { return %d; }" % int(sha256(raw).hexdigest()[:7], 16))
    (folder / "hhb_out/part.h").write_text("\n".join(header) + "\n")


def package(v7=False):
    work = WORK.parent / "npu_v7" if v7 else WORK
    files = {name: ROOT / name for name in FILES}
    graphs = list(candidates())
    if v7:
        files = {k: v for k, v in files.items() if k in (
            "src/inference/lichee_parts.py", "deploy/lichee/install_middle.sh", "scripts/compare_lichee.py")}
        graphs = ["ppe/down17", "ppe/block19", "ppe/down20"]
        graphs.extend(f"{role}/pool{i}" for role in ("spill", "ppe", "detector") for i in (10, 22))
    paths = ["graphs.txt"]
    for key in graphs:
        verify(work / key)
        for name in ("model.json", "probe.bin", "hhb_out/model.c", "hhb_out/hhb.bm",
                     "hhb_out/io.c", "hhb_out/io.h", "hhb_out/part.h"):
            paths.append(key + "/" + name)
    (work / "graphs.txt").write_text("\n".join(graphs) + "\n")
    checksums = []
    for name in paths:
        path = work / name
        if not path.stat().st_size:
            raise ValueError(path)
        checksums.append(f"{sha256(path.read_bytes()).hexdigest()}  {name}\n")
        files[work.name + "/" + name] = path
    manifest = work / "SHA256SUMS"
    manifest.write_text("".join(checksums))
    files[work.name + "/SHA256SUMS"] = manifest
    output = work.parent / ("iv7.tar.gz" if v7 else "iv6-parts.tar.gz")
    with tarfile.open(output, "w:gz", compresslevel=3, dereference=True) as archive:
        for name, file in files.items():
            archive.add(file, arcname=name, recursive=False)
    with tarfile.open(output) as archive:
        for member in archive:
            if not member.isfile() or archive.extractfile(member).read() != files[member.name].read_bytes():
                raise ValueError(member.name)
    print(output, len(graphs), "graphs", output.stat().st_size, "bytes")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--v7", action="store_true")
    package(parser.parse_args().v7)
