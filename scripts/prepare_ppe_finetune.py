"""Build the PPE fine-tuning dataset with its source manifest and Colab archive."""

import argparse
import csv
import hashlib
import json
import re
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_STORED, ZipFile

import numpy as np
import yaml
from PIL import Image, ImageOps

from .prepare_spill_v2 import Groups, fingerprints


ROOT = Path(__file__).resolve().parents[1]
SELECTION = Path(__file__).with_name("ppe_finetune_selection.csv")
SPLITS = ("train", "val", "test")
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
SOURCE_DIRS = {
    "v1": "construction safety.v1-release-640.yolo26",
    "v30": "Construction Site Safety.v30-raw-images_latestversion.yolo26",
}
TARGET_NAMES = {"v1": ("helmet", "vest"), "v30": ("Hardhat", "Safety Vest")}
REVIEWED = {"positive", "negative_person", "negative_context", "negative_background"}
DATA_YAML = {"train": "images/train", "val": "images/val", "test": "images/test",
             "names": {0: "helmet", 1: "vest"}}


@dataclass
class Record:
    source: str
    original_split: str
    image: Path
    label: Path | None
    stem: str
    selection: str = ""
    visual_group: str = ""
    scene_group: str = ""
    reason: str = ""
    split: str = ""
    size: tuple = ()
    sha: str = ""
    gray: np.ndarray | None = None
    phash: int = 0
    dhash: int = 0
    source_counts: Counter = field(default_factory=Counter)
    boxes: list = field(default_factory=list)

    @property
    def name(self):
        return f"{self.source}_{self.sha[:12]}{self.image.suffix.lower()}"


def images(path):
    if not path.is_dir():
        raise FileNotFoundError(path)
    return sorted(p for p in path.iterdir() if p.suffix.lower() in EXTENSIONS and p.is_file())


def source_stem(path):
    stem = path.name.split(".rf.", 1)[0] if ".rf." in path.name else path.stem
    return re.sub(r"_(jpg|png|jpeg)(_[^.]*)?$", "", stem, flags=re.I).lower()


def collect(datasets):
    metadata = {}
    records = []
    current = datasets / "ppe_v2_simple"
    previous_holdout = {p.stem for split in ("val", "test") for p in images(current / "images" / split)}
    for p in images(current / "images/train"):
        records.append(Record("legacy", "train", p, current / "labels/train" / f"{p.stem}.txt", p.stem))
    for p in images(datasets / "chv_original/images"):
        split = "previous_holdout" if p.stem in previous_holdout else "reference"
        records.append(Record("chv", split, p, None, p.stem))

    with SELECTION.open(newline="", encoding="utf-8") as file:
        choices = {(row["source"], row["image"]): row for row in csv.DictReader(file)}
    for source, dirname in SOURCE_DIRS.items():
        folder = datasets / dirname
        spec = yaml.safe_load((folder / "data.yaml").read_text(encoding="utf-8"))
        names = spec["names"]
        metadata[source] = {"classes": names, **spec.get("roboflow", {})}
        for split in ("train", "valid", "test"):
            for p in images(folder / split / "images"):
                choice = choices.pop((source, p.relative_to(folder).as_posix()), {})
                records.append(Record(source, split, p, folder / split / "labels" / f"{p.stem}.txt",
                                      source_stem(p), choice.get("selection", ""), choice.get("visual_group", "")))
    if choices:
        raise ValueError(f"Selection contains missing source images: {list(choices)[:5]}")
    return records, metadata


def inspect(items, metadata):
    mappings = {"legacy": {0: 0, 1: 1}}
    for source, target_names in TARGET_NAMES.items():
        names = metadata[source]["classes"]
        mappings[source] = {names.index(name): i for i, name in enumerate(target_names)}
    for item in items:
        try:
            item.sha = hashlib.sha256(item.image.read_bytes()).hexdigest()
            with Image.open(item.image) as original:
                original.load()
                image = ImageOps.exif_transpose(original)
                item.size = image.size
                item.gray = np.asarray(image.convert("L").resize((32, 32), Image.Resampling.LANCZOS),
                                       dtype=np.int16)
            if min(item.size) < 32:
                item.reason = "image_too_small"
            item.phash, item.dhash = fingerprints(item.gray)
        except (OSError, ValueError, Image.DecompressionBombError):
            item.reason = "invalid_image"
            continue

        if item.label is None:
            continue
        if not item.label.is_file():
            item.reason = item.reason or "label_missing"
            continue
        class_count = len(metadata[item.source]["classes"]) if item.source in metadata else 2
        try:
            for line in item.label.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                cls, *coordinates = line.split()
                cls = int(cls)
                x, y, w, h = map(float, coordinates)
                if not 0 <= cls < class_count or not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
                    raise ValueError("class or coordinates out of range")
                if min(x - w / 2, y - h / 2, 1 - x - w / 2, 1 - y - h / 2) < -1e-5:
                    raise ValueError("box outside the frame")
                item.source_counts[cls] += 1
                if cls in mappings[item.source]:
                    box = (mappings[item.source][cls], x, y, w, h)
                    if box not in item.boxes:
                        item.boxes.append(box)
        except (ValueError, OSError):
            item.reason = item.reason or "invalid_label"
            item.boxes.clear()


def duplicates(items):
    groups = Groups(len(items))
    positions = [i for i, item in enumerate(items) if item.gray is not None]
    hashes = np.array([(items[i].phash, items[i].dhash) for i in positions], dtype=np.uint64)
    exact, chv = {}, {}
    for i in positions:
        item = items[i]
        groups.join(exact.setdefault(item.sha, i), i)
        if item.source in ("chv", "v1") or (item.source == "v30" and re.fullmatch(r"ppe_\d+", item.stem)):
            groups.join(chv.setdefault(item.stem, i), i)

    for offset, i in enumerate(positions):
        distances = np.bitwise_count(hashes[offset + 1:] ^ hashes[offset])
        near = np.flatnonzero((distances[:, 0] <= 8) & (distances[:, 1] <= 10)) + offset + 1
        for key in near:
            j = positions[key]
            if groups.find(i) != groups.find(j) and np.abs(items[i].gray - items[j].gray).mean() <= 15:
                groups.join(i, j)
    return groups


def get_scenes(items, duplicates_group):
    scenes = Groups(len(items))
    keys = {}
    for i, item in enumerate(items):
        scenes.join(duplicates_group.find(i), i)
        if item.source != "v30":
            continue
        key = item.visual_group
        if key:
            scenes.join(keys.setdefault(("visual", key), i), i)
        # Roboflow can export frames of the same source video under MOV and MP4 names.
        named_clip = re.match(r"^(.+?)[_-](?:mp4|mov|avi)[_-]", item.stem, re.I)
        if named_clip:
            scenes.join(keys.setdefault(("clip", named_clip[1]), i), i)
    return scenes


def choose(items, duplicate_groups, scene_groups):
    duplicates_by_group, scenes = defaultdict(list), defaultdict(list)
    for i, item in enumerate(items):
        item.scene_group = f"scene_{scene_groups.find(i):04d}"
        duplicates_by_group[duplicate_groups.find(i)].append(item)
        scenes[scene_groups.find(i)].append(item)

    for group in duplicates_by_group.values():
        legacy = any(item.source == "legacy" for item in group)
        previous_chv = any(item.source == "chv" and item.original_split == "previous_holdout" for item in group)
        chv = any(item.source == "chv" for item in group)
        for item in group:
            if item.reason:
                continue
            if item.source == "chv":
                item.reason = "reference_only"
            elif item.source != "legacy" and (legacy or previous_chv or (item.source == "v30" and chv)):
                item.reason = "overlap_with_legacy_or_chv"
            elif item.source != "legacy" and item.selection not in REVIEWED:
                item.reason = "review_excluded" if item.selection == "exclude" else "outside_reviewed_selection"
            elif item.source != "legacy" and bool(item.boxes) != (item.selection == "positive"):
                item.reason = "review_and_labels_disagree"

        candidates = sorted((item for item in group if not item.reason),
                            key=lambda item: (item.source != "legacy", -len(item.boxes),
                                              -item.size[0] * item.size[1], item.image.as_posix()))
        for extra in candidates[1:]:
            extra.reason = "exact_or_near_duplicate"

    rebalance_pool = []
    for group in scenes.values():
        candidates = [item for item in group if not item.reason]
        if not candidates:
            continue
        v30_splits = {item.original_split for item in group if item.source == "v30"}
        protected = any(item.source in ("chv", "legacy") or
                        (item.source == "v30" and item.reason == "overlap_with_legacy_or_chv") for item in group)
        fold = "train"
        eligible_holdout = not protected and all(item.source == "v30" for item in candidates) and len(v30_splits) == 1
        if eligible_holdout:
            fold = {"test": "test", "valid": "val", "train": "train"}[v30_splits.pop()]
        frame_types = Counter()
        retained = []
        ordered = sorted(candidates, key=lambda x: (-len(x.boxes), x.selection != "negative_person",
                                                    x.image.as_posix()))
        for item in ordered:
            # Keep representative appearances of a clip without repeating backgrounds.
            signature = tuple(sorted({box[0] for box in item.boxes}))
            if item.source != "legacy" and frame_types[signature] >= 1:
                item.reason = "similar_scene_same_target_classes"
                continue
            item.split = fold
            retained.append(item)
            frame_types[signature] += 1
        if eligible_holdout and fold == "train":
            rebalance_pool.append(retained)

    # Original validation and test exports shrink after removing repeated scenes and old images.
    # Supplement them from complete v30 scenes without matches in the legacy references.
    def composition(group):
        counts = Counter()
        for item in group:
            classes = {box[0] for box in item.boxes}
            counts["helmet_images"] += 0 in classes
            counts["vest_images"] += 1 in classes
            counts["positive"] += bool(classes)
            counts["negative"] += not classes
            counts["negative_person"] += item.selection == "negative_person"
        return counts

    pool = [(group, composition(group)) for group in sorted(rebalance_pool, key=lambda g: g[0].sha)]
    minimum = Counter(positive=24, negative=12, helmet_images=12, vest_images=10, negative_person=5)
    for split in ("val", "test"):
        counts = composition(item for item in items if item.split == split)
        while deficits := minimum - counts:
            group, extra = max(pool, key=lambda p: sum((deficits & p[1]).values()), default=(None, Counter()))
            if not (deficits & extra):
                raise ValueError(f"Insufficient distinct v30 scenes for {split}: {deficits}")
            pool.remove((group, extra))
            for item in group:
                item.split = split
            counts.update(extra)


def write_dataset(output, datasets, items, metadata, weight):
    report = {source: {"source": metadata.get(source, {}), "images": 0, "source_objects": Counter(),
                       "target_positive": 0, "missing_labels": 0, "empty_source_labels": 0,
                       "rejected": Counter(), "selected": {split: Counter() for split in SPLITS}}
              for source in ("legacy", "v1", "v30", "chv")}
    for split in SPLITS:
        for kind in ("images", "labels"):
            (output / kind / split).mkdir(parents=True, exist_ok=True)
    with (output / "manifest.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["source", "image", "original_split", "sha256", "scene_group", "selection", "split",
                         "output_image", "helmet", "vest", "reason"])
        for item in items:
            info = report[item.source]
            info["images"] += 1
            info["source_objects"].update(item.source_counts)
            info["target_positive"] += bool(item.boxes)
            info["missing_labels"] += item.reason == "label_missing"
            info["empty_source_labels"] += (item.label is not None and item.label.is_file() and
                                            not item.source_counts and item.reason != "invalid_label")
            if item.reason:
                info["rejected"][item.reason] += 1
            else:
                counts = info["selected"][item.split]
                counts.update({"positive" if item.boxes else "negative": 1})
                counts.update("helmet" if box[0] == 0 else "vest" for box in item.boxes)
                shutil.copyfile(item.image, output / "images" / item.split / item.name)
                text = "".join(f"{cls} {x:.8f} {y:.8f} {w:.8f} {h:.8f}\n" for cls, x, y, w, h in item.boxes)
                (output / "labels" / item.split / Path(item.name).with_suffix(".txt")).write_text(text, encoding="utf-8")
            writer.writerow([item.source, item.image.relative_to(datasets), item.original_split, item.sha,
                             item.scene_group, item.selection, item.split, item.name if item.split else "",
                             sum(box[0] == 0 for box in item.boxes), sum(box[0] == 1 for box in item.boxes), item.reason])

    for split in SPLITS:
        counts = Counter()
        for info in report.values():
            counts.update(info["selected"][split])
        if not all(counts[key] for key in ("helmet", "vest", "negative")):
            raise ValueError(f"{split} needs both PPE classes and negatives: {counts}")
    (output / "data.yaml").write_text(yaml.safe_dump(DATA_YAML, sort_keys=False), encoding="utf-8")
    training = output / "training"
    training.mkdir()
    shutil.copyfile(weight, training / "ppe_baseline.pt")
    baseline_sha = hashlib.sha256(weight.read_bytes()).hexdigest()
    info = {"baseline_sha256": baseline_sha, "sources": report}
    (output / "report.json").write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return info


def make_archive(dataset, archive):
    with ZipFile(archive, "x", compression=ZIP_STORED) as bundle:
        for file in sorted(dataset.rglob("*")):
            if file.is_file():
                bundle.write(file, file.relative_to(dataset).as_posix())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", type=Path, default=ROOT / "datasets")
    parser.add_argument("--output", type=Path, default=ROOT / "datasets/ppe_finetune")
    parser.add_argument("--baseline", type=Path, default=ROOT / "models/best.pt")
    args = parser.parse_args()
    output = args.output.resolve()
    archive = output.with_suffix(".zip")
    if output.exists() or archive.exists():
        parser.error(f"Output already exists. Select a new --output: {output}")
    items, metadata = collect(args.datasets.resolve())
    inspect(items, metadata)
    duplicate_groups = duplicates(items)
    scene_groups = get_scenes(items, duplicate_groups)
    choose(items, duplicate_groups, scene_groups)
    with TemporaryDirectory(prefix=".ppe_finetune_", dir=output.parent) as stage:
        staged_dataset = Path(stage) / "dataset"
        staged_archive = Path(stage) / "dataset.zip"
        info = write_dataset(staged_dataset, args.datasets.resolve(), items, metadata, args.baseline)
        make_archive(staged_dataset, staged_archive)
        staged_dataset.rename(output)
        staged_archive.rename(archive)
    print(json.dumps(info, indent=2, ensure_ascii=False))
    print(output, archive, sep="\n")


if __name__ == "__main__":
    main()
