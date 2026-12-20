"""Package the optional PPE and spill split graphs for an existing iv4 installation."""
from hashlib import sha256
import json
from math import prod
from pathlib import Path
import re
import tarfile

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "runs/lichee/npu_split"
FILES = (
    "src/capture/cameras.py", "src/gui.py",
    "src/inference/lichee_npu.py", "src/monitoring/benchmark.py", "scripts/run_lichee.py",
    "scripts/compare_lichee.py", "deploy/lichee/run_board.sh", "deploy/lichee/install_middle.sh",
    "deploy/lichee/middle.c", "docs/lichee_split.md",
)


def verify(folder):
    meta = json.loads((folder / "model.json").read_text())
    graph = (folder / "hhb_out/model.c").read_text()
    inputs = re.findall(r"csinn_set_input\((\d+), (\w+), sess\)", graph)
    outputs = re.findall(r"csinn_set_output\((\d+), (\w+), sess\)", graph)
    names = dict(re.findall(r'(output_\d+)->name = "[^"]*?_(feature\d+)@@', graph))
    shapes = meta["input_shapes"] + meta["output_shapes"]
    if (meta["backend"] != folder.name or meta["sha256"] != sha256((ROOT / "models" / meta["weights"]).read_bytes()).hexdigest()
            or "CSINN_RM_NPU_GRAPH" not in graph or "CSINN_QUANT_INT8_ASYM" not in graph
            or "CSINN_RM_CPU_BASE_HYBRID" in graph
            or inputs != [(str(i), name) for i, name in enumerate(meta["inputs"])]
            or [(i, names.get(v)) for i, v in outputs] != [(str(i), name) for i, name in enumerate(meta["outputs"])]
            or (folder / "probe.bin").stat().st_size != 4 * sum(map(prod, shapes))):
        raise ValueError(f"Check weights, HHB ports and probe for {folder}")


def package():
    files = {name: ROOT / name for name in FILES}
    checksums = []
    for role in ("ppe", "spill"):
        for stage in ("11-16", "17-21"):
            folder = WORK / role / stage
            verify(folder)
            for name in ("model.json", "probe.bin", "hhb_out/model.c", "hhb_out/hhb.bm", "hhb_out/io.c", "hhb_out/io.h"):
                path = folder / name
                if not path.stat().st_size:
                    raise ValueError(path)
                checksums.append(f"{sha256(path.read_bytes()).hexdigest()}  {role}/{stage}/{name}\n")
                files[f"npu_split/{role}/{stage}/{name}"] = path
    manifest = WORK / "SHA256SUMS"
    manifest.write_text("".join(checksums))
    files["npu_split/SHA256SUMS"] = manifest
    output = WORK.parent / "iv5-split.tar.gz"
    with tarfile.open(output, "w:gz", compresslevel=3, dereference=True) as archive:
        for name, file in files.items():
            archive.add(file, arcname=name, recursive=False)
    with tarfile.open(output) as archive:
        for member in archive:
            if not member.isfile() or archive.extractfile(member).read() != files[member.name].read_bytes():
                raise ValueError(member.name)
    print(output, output.stat().st_size, "bytes")


if __name__ == "__main__":
    package()
