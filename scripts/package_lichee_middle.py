"""Build the incremental and standalone board kits without old hybrid graphs."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "runs/lichee/npu_middle"
FILES = (
    "src/capture/cameras.py", "src/gui.py",
    "src/main.py", "src/inference/lichee_npu.py", "src/inference/spill_detector.py",
    "src/monitoring/benchmark.py", "scripts/run_lichee.py", "scripts/compare_lichee.py",
    "deploy/lichee/run_board.sh", "deploy/lichee/middle.c", "deploy/lichee/install_middle.sh",
    "docs/lichee_performance.md", "docs/lichee_middle.md",
)


def full_files(files):
    base = WORK.parent / "industrial-vision-lichee-int8/npu_backbone"
    for role in ("detector", "ppe", "spill", "fire_smoke"):
        info = json.loads((base / role / "model.json").read_text())
        if info["backend"] != ("npu" if role == "fire_smoke" else "backbone"):
            raise ValueError(f"Unexpected base graph for {role}")
        weights = ROOT / "models" / info["weights"]
        if hashlib.sha256(weights.read_bytes()).hexdigest() != info["sha256"]:
            raise ValueError(weights)
        files[str(weights.relative_to(ROOT))] = weights
    for path in sorted(base.rglob("*")):
        if path.is_file() and path.name != "hhb_origin_cmd.txt":
            files[f"npu_board_v3/{path.relative_to(base)}"] = path
    for pattern in ("src/**/*.py", "configs/configuration.yaml", ".dockerignore", "data/*.mp4", "data/*.webm"):
        for path in sorted(ROOT.glob(pattern)):
            files[str(path.relative_to(ROOT))] = path
    for name in ("Dockerfile", "compose.yml", "compose.npu.yml", "install_models_on_board.sh",
                 "npu_model.c", "npu_run.c", "shl_page_alloc.c"):
        files[f"deploy/lichee/{name}"] = ROOT / "deploy/lichee" / name
    files["install.sh"] = ROOT / "deploy/lichee/install_board.sh"
    manifest = WORK.parent / "iv4-checksums.txt"
    manifest.write_text("".join(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {name}\n"
                                for name, path in files.items()))
    files["SHA256SUMS"] = manifest


def package(full=False):
    files = {path: ROOT / path for path in FILES}
    files["data/ab/spill2.mp4"] = ROOT / "data/spill2.mp4"
    files["data/ab/ppe2.mp4"] = ROOT / "data/ppe2.mp4"
    checksums = []
    for role in ("detector", "ppe", "spill"):
        folder = (WORK.parent / "middle_ppe_v2" if role == "ppe" else WORK) / role
        meta = json.loads((folder / "model.json").read_text())
        weights = ROOT / "models" / meta["weights"]
        graph = (folder / "hhb_out/model.c").read_text()
        if (hashlib.sha256(weights.read_bytes()).hexdigest() != meta["sha256"]
                or "CSINN_RM_NPU_GRAPH" not in graph or "CSINN_QUANT_INT8_ASYM" not in graph
                or "CSINN_RM_CPU_BASE_HYBRID" in graph
                or (folder / "probe.bin").stat().st_size != (1126400 + 768000) * 4):
            raise ValueError(f"Check weights, HHB graph and probe for {role}")
        for name in ("model.json", "probe.bin", "hhb_out/model.c", "hhb_out/hhb.bm", "hhb_out/io.c", "hhb_out/io.h"):
            path = folder / name
            checksums.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {role}/{name}\n")
            files[f"npu_middle/{role}/{name}"] = path
    manifest = WORK.parent / "iv4-middle-checksums.txt"
    manifest.write_text("".join(checksums))
    files["npu_middle/SHA256SUMS"] = manifest
    if full:
        full_files(files)
    output = WORK.parent / ("iv4.tar.gz" if full else "iv4-update.tar.gz")
    with tarfile.open(output, "w:gz", compresslevel=2, dereference=True) as archive:
        for name, file in files.items():
            archive.add(file, arcname=name, recursive=False)
    with tarfile.open(output) as archive:
        for member in archive:
            if not member.isfile() or archive.extractfile(member).read() != files[member.name].read_bytes():
                raise ValueError(member.name)
    print(output, output.stat().st_size, "bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    package(parser.parse_args().full)
