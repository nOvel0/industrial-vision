"""Сопоставление касок и жилетов с обнаруженными людьми."""

from dataclasses import replace

import lap
import numpy as np

from src.inference.types import Detection


BODY_REGIONS = {"helmet": (0.0, 0.35), "vest": (0.20, 0.75)}
DUPLICATE_IOU = 0.65
MIN_REGION_COVERAGE = 0.40
OWNER_MARGIN = 0.08


def intersection_area(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def coordinates(item: Detection):
    return item.x1, item.y1, item.x2, item.y2


def match_geometry(item: Detection, region) -> float:
    x1, y1, x2, y2 = region
    center_x = (item.x1 + item.x2) / 2
    center_y = (item.y1 + item.y2) / 2
    area = (item.x2 - item.x1) * (item.y2 - item.y1)
    if area <= 0 or not (x1 <= center_x <= x2 and y1 <= center_y <= y2):
        return 0.0
    coverage = intersection_area(coordinates(item), region) / area
    if coverage < MIN_REGION_COVERAGE:
        return 0.0
    distance = abs(center_x - (x1 + x2) / 2) / (x2 - x1) + abs(center_y - (y1 + y2) / 2) / (y2 - y1)
    return 0.75 * coverage + 0.25 * (1.0 - distance)


def clear_owner(scores):
    """Защищает соседние рамки, у которых геометрия уверенно указывает на разных людей."""
    best = int(scores.argmax())
    if scores[best] > 0 and all(scores[best] - value >= OWNER_MARGIN for i, value in enumerate(scores) if i != best):
        return best
    return None


def duplicate(a: Detection, b: Detection) -> bool:
    common = intersection_area(coordinates(a), coordinates(b))
    union = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - common
    return common > 0 and common / union >= DUPLICATE_IOU


def assign_equipment(people, equipment, class_name, frame_height):
    visible = []
    regions = []
    start, end = BODY_REGIONS[class_name]
    for person in people:
        height = person.y2 - person.y1
        bottom = person.y1 + height * end
        if class_name == "helmet" and person.y1 <= 1:
            continue
        if class_name == "vest" and bottom >= frame_height - 1:
            continue
        visible.append(person)
        regions.append((person.x1, person.y1 + height * start, person.x2, bottom))
    if not visible:
        return {}

    groups = []
    for item in sorted(equipment, key=lambda d: -d.confidence):
        if item.class_name != class_name:
            continue
        geometry = np.array([match_geometry(item, region) for region in regions])
        if not geometry.any():
            continue
        owner = clear_owner(geometry)
        for group in groups:
            representative = group[0][0]
            if owner is not None and any(
                previous_owner is not None and owner != previous_owner
                for _, _, previous_owner in group
            ):
                continue
            if duplicate(item, representative):
                group.append((item, geometry, owner))
                break
        else:
            groups.append([(item, geometry, owner)])

    if not groups:
        return {}
    scores = np.zeros((len(visible), len(groups) + len(visible)))
    choices = {}
    for column, group in enumerate(groups):
        for item, geometry, _ in group:
            for row, person in enumerate(visible):
                if not geometry[row]:
                    continue
                score = 0.65 * geometry[row] + 0.30 * item.confidence + 0.05 * (item.track_id == person.track_id)
                if score > scores[row, column]:
                    scores[row, column] = score
                    choices[row, column] = item

    # Нулевые запасные столбцы позволяют оставить трек без предмета.
    _, columns, _ = lap.lapjv(-scores, extend_cost=True)
    return {
        person.track_id: replace(choices[row, column], track_id=person.track_id)
        for row, (person, column) in enumerate(zip(visible, columns, strict=True))
        if (row, column) in choices
    }


def check_ppe(people: list[Detection], equipment: list[Detection], min_person_height: int, frame_height: int) -> list[dict]:
    eligible = [
        person for person in people
        if person.class_name == "person" and person.track_id is not None
        and person.y2 - person.y1 >= min_person_height and person.x2 > person.x1
    ]
    helmets = assign_equipment(eligible, equipment, "helmet", frame_height)
    vests = assign_equipment(eligible, equipment, "vest", frame_height)
    results = []
    for person in eligible:
        helmet = helmets.get(person.track_id)
        vest = vests.get(person.track_id)
        torso_bottom = person.y1 + (person.y2 - person.y1) * BODY_REGIONS["vest"][1]
        results.append({
            "person": person,
            "has_helmet": helmet is not None if person.y1 > 1 else None,
            "has_vest": vest is not None if torso_bottom < frame_height - 1 else None,
            "helmet": helmet,
            "vest": vest,
        })
    return results
