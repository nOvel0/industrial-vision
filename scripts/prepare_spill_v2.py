"""Аудит исходников и воспроизводимая сборка spill_v2 из манифеста отбора."""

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

import cv2
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageOps

from .prepare_spill import DATASETS

SPLITS = ("train", "val", "test")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
REVIEW = Path(__file__).with_name("spill_v2_selection.csv")


@dataclass(frozen=True)
class Source:
    folder: str
    classes: tuple[str, ...] = ()
    ignored: tuple[str, ...] = ()
    version: str = ""
    url: str = ""
    license: str = ""
    preprocessing: str = ""
    augmentations: str = ""


SOURCES = {
    "water_v10": Source(
        "------.v10i.coco-segmentation", ("water",), version="10",
        url="https://universe.roboflow.com/hhu-ppag0/-pjfeu", license="CC BY 4.0",
        preprocessing="640×640 stretch, auto-orient, equalization",
        augmentations="3 variants; flips, 90° and small rotations, crop, shear, exposure, blur, noise",
    ),
    "oil_v1": Source(
        "oil_spill.v1i.coco-segmentation", ("oil_spill",), version="1",
        url="https://universe.roboflow.com/oil-spillage/oil_spill-vddnj", license="CC BY 4.0",
        preprocessing="640×640 stretch, auto-orient", augmentations="none in export",
    ),
    "piap": Source(
        "Liquid_detaset", ("liquid",),
        url="https://mgv.sggw.edu.pl/article/view/9817",
        license="not specified in the local image archive",
    ),
    "waterspill": Source(
        "Waterspill.v4i.coco-segmentation", ("spillage", "Waterspill"), version="4",
        url="https://universe.roboflow.com/ai-label/waterspill/dataset/4", license="CC BY 4.0",
        preprocessing="640×640 fit with black edges, auto-orient", augmentations="none in export",
    ),
    "liquid_v26": Source(
        "Liquid_Computer_Vision.v26i.coco-segmentation",
        ("Battery Acid", "Bleach", "Coolant", "Fuel", "Hydraulic Fuel",
         "Isopropyl Alcohol", "Mineral Oil", "Motor Oil"),
        version="26", url="https://universe.roboflow.com/flower-id4cj/liquid_computer_vision-tkw2y/dataset/26",
        license="CC BY 4.0", augmentations="none in export",
    ),
    "cctv": Source(
        "water-spill-cctv-segmentation.v1i.coco-segmentation", ("water", "spill"), ("trash",),
        version="1", url="https://universe.roboflow.com/shah-alam/water-spill-cctv-segmentation/dataset/1",
        license="CC BY 4.0", preprocessing="640×640 stretch, auto-orient",
        augmentations="none in export",
    ),
    "dry": Source("dry_floor", license="mixed/unknown; supplied by the user"),
    "dry_old": Source("spill_yolo_seg", license="mixed/unknown; previous dry-floor selection"),
    "spillage": Source(
        "Spillage-Detection.v1i.coco-segmentation", ("Spillage",), version="1",
        url="https://universe.roboflow.com/object-detection-xxo4z/spillage-detection-jcyaz",
        license="CC BY 4.0", preprocessing="640×640 stretch, auto-orient",
        augmentations="none in export",
    ),
}


@dataclass
class Mask:
    segmentation: list | dict
    polygon: np.ndarray
    area: float
    bbox: list[float]


@dataclass
class Item:
    source: str
    key: str
    path: Path
    name: str
    source_split: str
    image_id: int | None = None
    declared_size: tuple[int, int] | None = None
    annotations: list[tuple[str, dict]] = field(default_factory=list)
    width: int = 0
    height: int = 0
    exif_orientation: int = 1
    sha: str = ""
    phash: int = 0
    dhash: int = 0
    gray: np.ndarray | None = None
    masks: list[Mask] = field(default_factory=list)
    issue: str = ""
    group_hint: str = ""
    original_id: str = ""

    @property
    def area_fraction(self):
        return max((mask.area for mask in self.masks), default=0) / max(1, self.width * self.height)


def video_group(source, name):
    """Извлекает только явно читаемые идентификаторы источников."""
    name = Path(name).stem.casefold()
    match = re.match(r"(.+?)_frame_\d+(?:_|$)|(.+?)(?:_mp4|-mp4)-\d+$", name)
    if source == "cctv" and match:
        return next(group for group in match.groups() if group)
    if source == "cctv" and name.startswith("vlcsnap-"):
        # У vlcsnap время снимка принадлежит дате, а не гарантированно отдельному ролику.
        return name[:18]
    if source == "cctv" and name.startswith("screenshot-"):
        return name[:21]
    if source == "waterspill":
        match = re.match(r"(liquid_.+)_(\d+)$", name)
        if match:
            return match[1]
        if re.match(r"img_90\d\d", name):
            return "img_90xx"
    if source == "water_v10":
        if name.startswith("-_20251111"):
            return "2025-11-11"
        match = re.fullmatch(r"img_(\d+)", name)
        if match:
            number = int(match[1])
            return "img_39xx_40xx" if number < 4100 else (
                "img_41xx" if number < 4200 else "img_44xx_45xx"
            )
        if re.match(r"w\d+", name):
            return "w_series"
    if source == "piap":
        return "piap_capture"
    if source == "spillage" and name.startswith("img_20230406_"):
        return "2023-04-06"
    if source == "oil_v1":
        match = re.match(r"([123])_-\d+", name)
        if match:
            return f"numbered_{match[1]}"
        if name.isdecimal():
            return "numbered_main"
        if "oil-rig-accidents" in name:
            return "oil_rig_accidents"
    return ""


def collect(root):
    items = []
    source_info = {}
    for tag, spec in SOURCES.items():
        folder = root / spec.folder
        if not folder.is_dir():
            raise FileNotFoundError(folder)
        stats = Counter()
        classes = Counter()
        formats = Counter()
        annotation_files = {}
        if tag in ("dry", "dry_old"):
            paths = folder.iterdir() if tag == "dry" else (folder / "images").glob("*/dry_floor_*")
            for path in sorted(paths):
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                    items.append(Item(tag, f"{tag}:{path.relative_to(folder).as_posix()}",
                                      path, path.name, path.parent.name if tag == "dry_old" else ""))
                    stats.update(("images", "without_annotations"))
        else:
            annotation_paths = sorted(folder.glob("*/_annotations.coco.json"))
            if tag == "piap":
                annotation_paths = [folder / "annotations" / "instances_default.json"]
            if not annotation_paths:
                raise FileNotFoundError(f"COCO JSON отсутствует в {folder}")
            for ann_file in annotation_paths:
                contents = ann_file.read_bytes()
                annotation_files[ann_file.relative_to(folder).as_posix()] = hashlib.sha256(contents).hexdigest()
                coco = json.loads(contents)
                categories = {row["id"]: row["name"] for row in coco["categories"]}
                split = ann_file.parent.name
                image_dir = folder / "images" if tag == "piap" else ann_file.parent
                by_id = {}
                for row in coco["images"]:
                    path = image_dir / row["file_name"]
                    if not path.resolve().is_relative_to(image_dir.resolve()):
                        raise ValueError(f"Путь вне источника: {path}")
                    name = (row.get("extra") or {}).get("name") or path.name
                    item = Item(tag, f"{tag}:{path.relative_to(folder).as_posix()}", path,
                                name, split, row["id"], (row["width"], row["height"]))
                    if row["id"] in by_id:
                        by_id[row["id"]].issue = item.issue = "duplicate_coco_image_id"
                    by_id[row["id"]] = item
                    items.append(item)
                    stats["images"] += 1
                seen_annotations = set()
                for row in coco["annotations"]:
                    category = categories.get(row["category_id"], f"unknown:{row['category_id']}")
                    segmentation = row.get("segmentation")
                    formats["RLE" if isinstance(segmentation, dict) else (
                        "polygon" if isinstance(segmentation, list) and segmentation else "empty"
                    )] += 1
                    classes[category] += 1
                    stats["annotations"] += 1
                    item = by_id.get(row["image_id"])
                    if item is None:
                        stats["orphan_annotations"] += 1
                        continue
                    if row["id"] in seen_annotations:
                        item.issue = "duplicate_coco_annotation_id"
                    seen_annotations.add(row["id"])
                    item.annotations.append((category, row))
                stats["without_annotations"] += sum(not item.annotations for item in by_id.values())
        source_info[tag] = {
            **vars(spec), **stats,
            "classes_found": dict(sorted(classes.items())),
            "formats_found": dict(formats),
            "annotation_files_sha256": annotation_files,
        }
    for item in items:
        item.group_hint = video_group(item.source, item.name)
        if item.source == "water_v10":
            item.original_id = item.name.casefold()
    if len({item.key for item in items}) != len(items):
        raise ValueError("Дублирующиеся пути изображений в исходных COCO")
    return items, source_info


def rle_mask(segmentation, width, height):
    if segmentation["size"] != [height, width]:
        raise ValueError("rle_size_mismatch")
    counts = segmentation["counts"]
    if isinstance(counts, str):
        runs = []
        index = 0
        while index < len(counts):
            number = shift = 0
            while True:
                if index >= len(counts) or shift > 35:
                    raise ValueError("invalid_rle_counts")
                char = ord(counts[index]) - 48
                if not 0 <= char <= 63:
                    raise ValueError("invalid_rle_counts")
                index += 1
                number |= (char & 31) << shift
                shift += 5
                if not char & 32:
                    if char & 16:
                        number -= 1 << shift
                    break
            if len(runs) > 2:
                number += runs[-2]
            runs.append(number)
    else:
        runs = counts
    if not isinstance(runs, list) or any(type(n) is not int or n < 0 for n in runs):
        raise ValueError("invalid_rle_counts")
    if sum(runs) != width * height:
        raise ValueError("invalid_rle_length")
    flat = np.zeros(width * height, dtype=np.uint8)
    offset = 0
    for i, count in enumerate(runs):
        if i % 2:
            flat[offset:offset + count] = 1
        offset += count
    return np.ascontiguousarray(flat.reshape((height, width), order="F"))


def rasterize(points, width, height):
    canvas = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(canvas, [np.rint(points).astype(np.int32)], 1)
    return canvas


def mask_from_coco(segmentation, width, height):
    if isinstance(segmentation, list):
        for part in segmentation:
            if not isinstance(part, list) or len(part) < 6 or len(part) % 2:
                raise ValueError("invalid_polygon")
        if not segmentation:
            raise ValueError("missing_polygon")
        parts = [np.asarray(part, dtype=np.float64).reshape(-1, 2) for part in segmentation]
        for points in parts:
            if not np.isfinite(points).all():
                raise ValueError("nonfinite_polygon")
            if (points < 0).any() or (points > (width, height)).any():
                raise ValueError("polygon_outside_image")
            if len(np.unique(points, axis=0)) < 3 or cv2.contourArea(points.astype(np.float32)) <= 0:
                raise ValueError("degenerate_polygon")
        if len(parts) == 1:
            points = parts[0]
            area = cv2.contourArea(points.astype(np.float32))
            low = points.min(axis=0)
            bbox = [*low, *(points.max(axis=0) - low)]
            return Mask(segmentation, points, area, [float(v) for v in bbox])

        bitmap = np.zeros((height, width), dtype=np.uint8)
        # В COCO массив полигонов задаёт объединение частей экземпляра.
        for points in parts:
            bitmap |= rasterize(points, width, height)
    elif isinstance(segmentation, dict):
        bitmap = rle_mask(segmentation, width, height)
    else:
        raise ValueError("missing_polygon")

    contours, hierarchy = cv2.findContours(bitmap, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) != 1 or hierarchy is None:
        raise ValueError("mask_with_holes_or_multiple_parts")
    points = contours[0].reshape(-1, 2).astype(np.float64)
    if len(points) < 3 or cv2.contourArea(points.astype(np.float32)) <= 0:
        raise ValueError("degenerate_mask_contour")
    approximation = rasterize(points, width, height)
    intersection = np.count_nonzero(bitmap & approximation)
    union = np.count_nonzero(bitmap | approximation)
    if intersection / union < 0.97:
        raise ValueError("lossy_mask_contour")
    return Mask(segmentation, points, float(bitmap.sum()), list(cv2.boundingRect(bitmap)))


def hash_bits(bits):
    return int.from_bytes(np.packbits(bits).tobytes(), byteorder="big")


def fingerprints(gray):
    low = cv2.dct(cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32))
    frequencies = low[:8, :8].ravel()[1:]
    edges = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    return hash_bits(frequencies > np.median(frequencies)), hash_bits(edges[:, 1:] > edges[:, :-1])


def inspect(items):
    """Декодирует каждый исходник и проверяет каждую целевую маску."""
    for item in items:
        try:
            item.sha = hashlib.sha256(item.path.read_bytes()).hexdigest()
            with Image.open(item.path) as image:
                item.exif_orientation = image.getexif().get(274, 1)
                image.load()
                oriented = ImageOps.exif_transpose(image)
                item.width, item.height = oriented.size
                if item.declared_size and item.declared_size != oriented.size:
                    item.issue = item.issue or "coco_image_size_mismatch"
                if min(oriented.size) < 64:
                    item.issue = item.issue or "image_too_small"
                reduced = oriented.convert("L").resize((32, 32), Image.Resampling.LANCZOS)
                item.gray = np.asarray(reduced)
        except (OSError, ValueError, Image.DecompressionBombError):
            item.issue = item.issue or "missing_or_corrupt_image"
            continue
        item.phash, item.dhash = fingerprints(item.gray)
        spec = SOURCES[item.source]
        for category, row in item.annotations:
            if category in spec.ignored:
                continue
            if category not in spec.classes:
                item.issue = item.issue or "unexpected_category"
                continue
            try:
                item.masks.append(mask_from_coco(row.get("segmentation"), item.width, item.height))
            except (KeyError, ValueError, TypeError, cv2.error) as exc:
                issue = str(exc) if isinstance(exc, ValueError) else "invalid_segmentation"
                item.issue = item.issue or issue


class Groups:
    def __init__(self, size):
        self.parent = list(range(size))

    def find(self, index):
        while self.parent[index] != index:
            self.parent[index] = self.parent[self.parent[index]]
            index = self.parent[index]
        return index

    def join(self, a, b):
        self.parent[self.find(b)] = self.find(a)


def duplicate_clusters(items):
    """Вместе с точными копиями связывает близкие кадры по двум хешам и яркости."""
    groups = Groups(len(items))
    positions = [i for i, item in enumerate(items) if item.gray is not None]
    phashes = np.array([items[i].phash for i in positions], dtype=np.uint64)
    dhashes = np.array([items[i].dhash for i in positions], dtype=np.uint64)
    exact = {}
    for i in positions:
        sha = items[i].sha
        groups.join(exact.setdefault(sha, i), i)
    for k, i in enumerate(positions):
        near = np.flatnonzero(np.bitwise_count(phashes[k + 1:] ^ phashes[k]) <= 7) + k + 1
        near = near[np.bitwise_count(dhashes[near] ^ dhashes[k]) <= 9]
        for offset in near:
            j = positions[offset]
            if groups.find(i) == groups.find(j):
                continue
            a, b = items[i], items[j]
            aspect_a, aspect_b = a.width / a.height, b.width / b.height
            if min(aspect_a, aspect_b) / max(aspect_a, aspect_b) < 0.72:
                continue
            if abs(a.gray.astype(np.int16) - b.gray).mean() <= 13:
                groups.join(i, j)
    buckets = defaultdict(list)
    for i in positions:
        buckets[groups.find(i)].append(i)
    return {i: members for members in buckets.values() for i in members if len(members) > 1}


def audit_rows(items, duplicates):
    for i, item in enumerate(items):
        group = duplicates.get(i, [])
        yield {
            "index": i, "key": item.key, "source": item.source, "original_name": item.name,
            "source_split": item.source_split, "coco_image_id": item.image_id,
            "width": item.width, "height": item.height, "sha256": item.sha,
            "group_hint": item.group_hint, "original_id": item.original_id,
            "annotations": len(item.annotations), "masks": len(item.masks),
            "max_mask_fraction": round(item.area_fraction, 7), "issue": item.issue,
            "duplicate_cluster": min(group) if group else "",
            "duplicate_cluster_size": len(group),
        }


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        raise ValueError(f"Нет строк для {path}")
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def draw_example(item, size):
    with Image.open(item.path) as file:
        image = ImageOps.exif_transpose(file).convert("RGB")
        image.thumbnail(size, Image.Resampling.LANCZOS)
    if not item.masks:
        return image
    overlay = Image.new("RGBA", image.size)
    draw = ImageDraw.Draw(overlay)
    scale = np.array(image.size) / (item.width, item.height)
    for mask in item.masks:
        points = [tuple(point) for point in mask.polygon * scale]
        draw.polygon(points, fill=(255, 50, 178, 72), outline=(255, 90, 204, 240), width=1)
    return Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")


def contact_sheet(path, examples, columns=6, tile_size=(194, 149)):
    tile_width, tile_height = tile_size
    rows = (len(examples) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * tile_width, rows * tile_height), "#17191c")
    draw = ImageDraw.Draw(sheet)
    for i, (item, label) in enumerate(examples):
        x, y = i % columns * tile_width, i // columns * tile_height
        image = draw_example(item, (tile_width - 6, tile_height - 29))
        sheet.paste(image, (x + (tile_width - image.width) // 2, y))
        draw.text((x + 3, y + tile_height - 26), label[:32], fill="#f4f4f5")
        detail = f"{item.source} | {'%.2f%%' % (100 * item.area_fraction) if item.masks else 'dry'}"
        draw.text((x + 3, y + tile_height - 13), detail, fill="#c0c2c6")
    sheet.save(path, quality=92)


def read_review(path):
    with path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    required = {"key", "sha256", "decision", "group", "split", "camera", "surface", "reason"}
    review = {}
    for row in rows:
        if not required.issubset(row) or row["key"] in review:
            raise ValueError(f"Некорректная или повторная строка манифеста: {row}")
        if row["decision"] not in {"positive", "negative", "reject"} or not row["reason"]:
            raise ValueError(f"Не указано решение: {row}")
        if row["decision"] != "reject" and (row["split"] not in SPLITS or not row["group"]):
            raise ValueError(f"Не указаны сцена и split: {row}")
        review[row["key"]] = row
    return review


def subdivide_rejections(items, duplicates, review):
    by_key = {item.key: i for i, item in enumerate(items)}
    if unknown := review.keys() - by_key.keys():
        raise ValueError(f"В манифесте есть неизвестные изображения: {sorted(unknown)[:5]}")

    selected = {}
    excluded = {}
    for i, item in enumerate(items):
        row = review.get(item.key)
        if row and row["sha256"] != item.sha:
            raise ValueError(f"Исходник изменился после отбора: {item.key}")
        if item.issue:
            excluded[i] = item.issue
        elif row and row["decision"] == "reject":
            excluded[i] = row["reason"]
        elif row:
            if bool(item.masks) != (row["decision"] == "positive"):
                raise ValueError(f"Решение не совпадает с наличием контура: {item.key}")
            selected[i] = row
        else:
            if not item.masks:
                excluded[i] = "unconfirmed_background"
            elif item.source == "cctv" and (
                item.group_hint in {"flood3", "garage1", "outdoor1"}
                or "wentzville" in item.group_hint or item.group_hint.startswith("whatsapp-")
            ):
                excluded[i] = "out_of_domain_cctv_series"
            else:
                excluded[i] = "not_selected_or_unreviewed"

    # Переиспользованный файл с разной полярностью требует проверки, даже если один вариант выбран.
    exact_classes = defaultdict(set)
    for item in items:
        if item.sha and not item.issue:
            exact_classes[item.sha].add(bool(item.masks))
    for i in list(selected):
        if len(exact_classes[items[i].sha]) > 1:
            selected.pop(i)
            excluded[i] = "exact_duplicate_with_conflicting_labels"

    related = Groups(len(items))
    group_members = {}
    for i, item in enumerate(items):
        group_ids = []
        if i in selected:
            group_ids.append(("review", selected[i]["group"]))
        if item.group_hint:
            group_ids.append((item.source, item.group_hint))
        if item.original_id:
            group_ids.append((item.source, item.original_id))
        if i in duplicates:
            group_ids.append(("visual", min(duplicates[i])))
        for group in group_ids:
            related.join(group_members.setdefault(group, i), i)
    group_splits = {}
    for i, row in selected.items():
        previous = group_splits.setdefault(related.find(i), i)
        if selected[previous]["split"] != row["split"]:
            raise ValueError(f"Связанные изображения разделены: {items[previous].key} и {items[i].key}")

    # Оставляем по одному примеру каждой полярности в кластере. Сухой и мокрый
    # кадр одной сцены могут отличаться только пятном, но проходят в один split.
    for group in {min(indexes): indexes for indexes in duplicates.values()}.values():
        for positive in (False, True):
            candidates = [i for i in group if i in selected and bool(items[i].masks) == positive]
            if not candidates:
                continue
            keep = max(candidates, key=lambda i: (items[i].width * items[i].height, -i))
            for i in candidates:
                if i != keep:
                    selected.pop(i)
                    kind = "exact_duplicate" if items[i].sha == items[keep].sha else "near_duplicate"
                    excluded[i] = f"{kind}:{items[keep].key}"
            for i in group:
                if (excluded.get(i) in {"not_selected_or_unreviewed", "unconfirmed_background"}
                        and bool(items[i].masks) == positive):
                    kind = "exact_duplicate" if items[i].sha == items[keep].sha else "near_duplicate"
                    excluded[i] = f"{kind}:{items[keep].key}"
    selected_originals = {items[i].original_id for i in selected if items[i].original_id}
    for i, item in enumerate(items):
        if item.original_id in selected_originals and excluded.get(i) == "not_selected_or_unreviewed":
            excluded[i] = "alternate_version_of_selected_original"
    representatives = {}
    for i in range(len(items)):
        representatives.setdefault(related.find(i), i)
    return selected, excluded, [representatives[related.find(i)] for i in range(len(items))]


def yolo_labels(coco, split, folder):
    by_image = defaultdict(list)
    for ann in coco["annotations"]:
        by_image[ann["image_id"]].append(ann)
    for image in coco["images"]:
        path = folder / "labels" / split / Path(image["file_name"]).with_suffix(".txt").name
        lines = []
        width, height = image["width"], image["height"]
        for ann in by_image[image["id"]]:
            polygon = mask_from_coco(ann["segmentation"], width, height).polygon / (width, height)
            lines.append("0 " + " ".join(f"{coord:.9f}" for coord in polygon.ravel()))
        path.write_text("".join(line + "\n" for line in lines), encoding="utf-8")


def write_split(items, selected, folder, split):
    images = folder / "images" / split
    images.mkdir(parents=True)
    (folder / "labels" / split).mkdir(parents=True)
    coco = {
        "info": {"description": f"Industrial Vision spill_v2 {split}"},
        "licenses": [],
        "categories": [{"id": 1, "name": "spill", "supercategory": "hazard"}],
        "images": [], "annotations": [],
    }
    licenses = {}
    stats = Counter()
    mask_sizes = Counter()
    previews = defaultdict(list)
    for i, row in selected.items():
        if row["split"] != split:
            continue
        item = items[i]
        spec = SOURCES[item.source]
        out = f"{item.source}_{i:05d}{item.path.suffix.lower()}"
        target = images / out
        if item.exif_orientation == 1:
            shutil.copyfile(item.path, target)
        else:
            with Image.open(item.path) as file:
                ImageOps.exif_transpose(file).save(target)
        license_key = (spec.license or "unspecified", spec.url)
        if license_key not in licenses:
            licenses[license_key] = len(licenses) + 1
            coco["licenses"].append({"id": licenses[license_key], "name": license_key[0],
                                     "url": "https://creativecommons.org/licenses/by/4.0/"
                                     if spec.license == "CC BY 4.0" else ""})
        coco["images"].append({
            "id": i + 1, "file_name": out, "width": item.width, "height": item.height,
            "license": licenses[license_key], "source": item.source, "source_url": spec.url,
            "source_key": item.key, "source_name": item.name, "source_sha256": item.sha,
            "source_version": spec.version, "source_split": item.source_split, "source_image_id": item.image_id,
            "group": row["group"], "camera": row["camera"], "surface": row["surface"],
        })
        original = [(category, ann) for category, ann in item.annotations if category in spec.classes]
        for mask, (category, ann) in zip(item.masks, original, strict=True):
            coco["annotations"].append({
                "id": len(coco["annotations"]) + 1, "image_id": i + 1,
                "category_id": 1, "segmentation": mask.segmentation,
                "area": mask.area, "bbox": mask.bbox, "iscrowd": 0,
                "source_category": category, "source_annotation_id": ann["id"],
            })
            fraction = mask.area / (item.width * item.height)
            size = "<0.1%" if fraction < 0.001 else (
                "0.1–<1%" if fraction < 0.01 else "1–<5%" if fraction < 0.05 else "≥5%"
            )
            mask_sizes[size] += 1
        stats["positive" if item.masks else "negative"] += 1
        stats["small_positive"] += bool(item.masks) and item.area_fraction < 0.01
        stats["masks"] += len(item.masks)
        previews[item.source].append((item, f"{split} | {item.name}"))
    if not stats["positive"] or not stats["negative"]:
        raise ValueError(f"В {split} нужны проверенные позитивы и негативы")
    write_json(folder / "annotations" / f"instances_{split}.json", coco)
    yolo_labels(coco, split, folder)
    examples = []
    for tag, candidates in previews.items():
        positives = sorted((pair for pair in candidates if pair[0].masks), key=lambda pair: pair[0].area_fraction)
        negatives = [pair for pair in candidates if not pair[0].masks]
        examples.extend(positives[:1] + (positives[-1:] if len(positives) > 1 else []) + negatives[:2])
    contact_sheet(folder / "previews" / f"{split}.jpg", examples)
    return {**stats, "mask_sizes": {size: mask_sizes[size] for size in ("<0.1%", "0.1–<1%", "1–<5%", "≥5%")}}


def verify(folder):
    """Читает полученный COCO и сопоставляет каждый контур с фактическим TXT."""
    config = yaml.safe_load((folder / "data.yaml").read_text(encoding="utf-8"))
    if config["names"] != {0: "spill"}:
        raise ValueError("Ожидается один YOLO-класс spill")
    seen_groups = {}
    seen_images = set()
    seen_source_hashes = set()
    expected = {}
    with (folder / "manifest.csv").open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            if row["decision"] == "excluded":
                continue
            if row["key"] in expected or row["decision"] not in {"positive", "negative"}:
                raise ValueError(f"Некорректная запись в итоговом манифесте: {row['key']}")
            expected[row["key"]] = row
    totals = {}
    for split in SPLITS:
        image_dir = folder / config[split]
        label_dir = folder / "labels" / split
        coco = json.loads((folder / "annotations" / f"instances_{split}.json").read_text())
        images = {image["id"]: image for image in coco["images"]}
        if len(images) != len(coco["images"]) or coco["categories"] != [
            {"id": 1, "name": "spill", "supercategory": "hazard"}
        ]:
            raise ValueError(f"Некорректный COCO: {split}")
        if {path.name for path in image_dir.iterdir()} != {image["file_name"] for image in images.values()}:
            raise ValueError(f"COCO и файлы изображений расходятся: {split}")
        if {path.stem for path in label_dir.glob("*.txt")} != {
            Path(image["file_name"]).stem for image in images.values()
        }:
            raise ValueError(f"COCO и файлы TXT расходятся: {split}")
        per_image = defaultdict(list)
        ann_ids = set()
        for ann in coco["annotations"]:
            if ann["id"] in ann_ids or ann["image_id"] not in images or ann["category_id"] != 1:
                raise ValueError(f"Некорректная ссылка COCO: {ann['id']}")
            ann_ids.add(ann["id"])
            per_image[ann["image_id"]].append(ann)
        for image_id, image in images.items():
            path = image_dir / image["file_name"]
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            source_hash = image["source_sha256"]
            if (digest in seen_images or source_hash in seen_source_hashes
                    or seen_groups.setdefault(("group", image["group"]), split) != split):
                raise ValueError(f"Дубликат или разделённая группа: {path}")
            seen_images.add(digest)
            seen_source_hashes.add(source_hash)
            row = expected.pop(image["source_key"], None)
            if (row is None or row["split"] != split or row["sha256"] != source_hash
                    or (row["decision"] == "positive") != bool(per_image[image_id])):
                raise ValueError(f"COCO и манифест расходятся: {path}")
            for column in ("scene_component", "duplicate_cluster"):
                if row[column] and seen_groups.setdefault((column, row[column]), split) != split:
                    raise ValueError(f"Связанные кадры в разных split: {path}")
            with Image.open(path) as file:
                if file.size != (image["width"], image["height"]):
                    raise ValueError(f"Размер COCO не совпадает с изображением: {path}")
                file.verify()
            label = label_dir / path.with_suffix(".txt").name
            lines = label.read_text(encoding="utf-8").splitlines()
            for line, ann in zip(lines, per_image[image_id], strict=True):
                width, height = image["width"], image["height"]
                mask = mask_from_coco(ann["segmentation"], width, height)
                label_class, *coords = line.split()
                points = np.asarray(coords, dtype=np.float64).reshape(-1, 2)
                expected_points = mask.polygon / (width, height)
                if (label_class != "0" or points.shape != expected_points.shape
                        or not np.allclose(expected_points, points, rtol=0, atol=6e-10)
                        or not np.allclose(mask.bbox, ann["bbox"])
                        or not np.isclose(mask.area, ann["area"])):
                    raise ValueError(f"Экспорт изменил геометрию: {label}")
        positive_count = sum(bool(per_image[image_id]) for image_id in images)
        if not 0 < positive_count < len(images):
            raise ValueError(f"В {split} нужны позитивные и негативные изображения")
        totals[split] = {"images": len(images), "masks": len(ann_ids),
                         "positive": positive_count, "negative": len(images) - positive_count}
    if expected:
        raise ValueError("Некоторые изображения из манифеста отсутствуют в COCO")
    return totals


def build(items, source_info, duplicates, review, output, initial_weights):
    archive = output.with_suffix(".zip")
    if output.exists() or archive.exists():
        raise FileExistsError(f"Каталог или ZIP уже существует: {output}")
    selected, excluded, scene_components = subdivide_rejections(items, duplicates, review)
    reviewed = Counter(items[i].source for i in selected)
    by_source = {}
    for tag in source_info:
        by_source[tag] = {
            "selected": reviewed[tag],
            "exact_duplicate_members": 0,
            "visual_cluster_members": sum(i in duplicates for i, item in enumerate(items) if item.source == tag),
            "splits": {
                split: dict(Counter(row["decision"] for i, row in selected.items()
                                    if items[i].source == tag and row["split"] == split))
                for split in SPLITS
            },
            "excluded": dict(Counter(reason.partition(":")[0] for i, reason in excluded.items()
                                     if items[i].source == tag)),
            "technical_issues": dict(Counter(items[i].issue for i in excluded
                                            if items[i].source == tag and items[i].issue)),
        }
    source_hashes = Counter(item.sha for item in items if item.gray is not None)
    for item in items:
        if source_hashes[item.sha] > 1:
            by_source[item.source]["exact_duplicate_members"] += 1
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        folder = Path(temporary) / output.name
        (folder / "annotations").mkdir(parents=True)
        (folder / "previews").mkdir()
        totals = {split: write_split(items, selected, folder, split) for split in SPLITS}
        (folder / "data.yaml").write_text(
            "train: images/train\nval: images/val\ntest: images/test\nnames:\n  0: spill\n",
            encoding="utf-8",
        )
        rows = []
        for i, base in enumerate(audit_rows(items, duplicates)):
            review_row = review.get(base["key"], {})
            rows.append({
                **base, "decision": selected.get(i, {}).get("decision", "excluded"),
                "review_decision": review_row.get("decision", ""), "split": selected.get(i, {}).get("split", ""),
                "group": review_row.get("group", ""), "scene_component": scene_components[i],
                "camera": review_row.get("camera", ""),
                "surface": review_row.get("surface", ""),
                "hard_confidence": review_row.get("hard_confidence", ""),
                "reason": excluded.get(i, review_row.get("reason", "")),
            })
        write_csv(folder / "manifest.csv", rows)
        warm_start = None
        if initial_weights is not None:
            target = folder / "training" / initial_weights.name
            target.parent.mkdir()
            shutil.copyfile(initial_weights, target)
            warm_start = {"file": target.relative_to(folder).as_posix(),
                          "sha256": hashlib.sha256(target.read_bytes()).hexdigest()}
        write_json(folder / "report.json", {
            "sources": source_info, "by_source": by_source, "splits": totals,
            "review_rows": len(review), "duplicate_clusters": len({min(group) for group in duplicates.values()}),
            "duplicate_members": len(duplicates),
            "exact_duplicate_files": sum(size for size in source_hashes.values() if size > 1),
            "scene_components_by_split": {
                split: len({scene_components[i] for i, row in selected.items() if row["split"] == split})
                for split in SPLITS
            },
            "initial_weights": warm_start,
            "verification": verify(folder),
        })
        zipped = Path(temporary) / archive.name
        with ZipFile(zipped, "w", compression=ZIP_STORED) as bundle:
            for path in sorted(folder.rglob("*")):
                if path.is_file():
                    bundle.write(path, path.relative_to(folder.parent))
        folder.rename(output)
        zipped.rename(archive)
    print(json.dumps(totals, ensure_ascii=False, indent=2))
    print(output, archive, sep="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("audit", "build", "verify"))
    parser.add_argument("--datasets", type=Path, default=DATASETS)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--review", type=Path, default=REVIEW)
    parser.add_argument("--initial-weights", type=Path)
    options = parser.parse_args()
    output = options.output or options.datasets / "spill_v2"
    if options.action == "verify":
        print(json.dumps(verify(output), ensure_ascii=False, indent=2))
        return
    items, source_info = collect(options.datasets)
    inspect(items)
    duplicates = duplicate_clusters(items)
    if options.action == "audit":
        folder = options.output or options.datasets / "spill_v2_audit"
        folder.mkdir(parents=True, exist_ok=True)
        write_json(folder / "sources.json", source_info)
        write_csv(folder / "inventory.csv", audit_rows(items, duplicates))
        print(folder)
        return
    build(items, source_info, duplicates, read_review(options.review), output, options.initial_weights)


if __name__ == "__main__":
    main()
