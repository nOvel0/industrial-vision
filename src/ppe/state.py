"""Оценка видимости PPE и сглаживание статусов для интерфейса."""

from collections import deque

from src.ppe.analyzer import BODY_REGIONS, coordinates, intersection_area


def status_text(status: bool | None) -> str:
    if status is None:
        return "unknown"
    return "found" if status else "not found"


def reliable_position(previous, current) -> bool:
    if previous is None:
        return False
    old_height = previous[3] - previous[1]
    new_height = current[3] - current[1]
    overlap = intersection_area(previous, current)
    smaller = min((previous[2] - previous[0]) * old_height, (current[2] - current[0]) * new_height)
    return max(old_height, new_height) <= 1.6 * min(old_height, new_height) and overlap >= 0.25 * smaller


def equipment_in_frame(item, frame_width, frame_height):
    return (
        item is not None
        and 0 < item.x1 < item.x2 < frame_width - 1
        and 0 < item.y1 < item.y2 < frame_height - 1
    )


def body_visible(person, item, class_name, objects, frame_width, frame_height):
    left, top, right, bottom = coordinates(person)
    width, height = right - left, bottom - top
    # При кадрировании положительная детекция помогает только если её рамка целиком в кадре.
    evidence = equipment_in_frame(item, frame_width, frame_height)
    if class_name == "helmet" and top <= 1:
        return False
    if not evidence and (left <= 1 or right >= frame_width - 1):
        return False
    # Широкий bbox может содержать только верх тела, например за ограждением.
    if class_name == "vest" and not evidence and (
        top <= 1 or bottom >= frame_height - 1 or width >= 0.8 * height
    ):
        return False

    start, end = BODY_REGIONS[class_name]
    inset = 0.27 if class_name == "helmet" else 0.15
    region = (left + inset * width, top + start * height, right - inset * width, top + end * height)
    if evidence:
        region = coordinates(item)
    area = (region[2] - region[0]) * (region[3] - region[1])
    # Частичное перекрытие bbox само по себе не отменяет видимую детекцию PPE.
    occlusion_limit = 0.60 if evidence else 0.40
    for obj in objects:
        if obj is person or (obj.class_name == "person" and obj.track_id == person.track_id):
            continue
        # Нижняя точка bbox служит приближением глубины для людей на одном полу.
        if obj.y2 <= bottom + 0.08 * height:
            continue
        if intersection_area(region, coordinates(obj)) >= occlusion_limit * area:
            return False
    return True


class PPEState:
    def __init__(self):
        self.reset()

    def reset(self):
        self.positions = {}
        self.display_history = {}

    def update(self, results, objects, frame_width, frame_height):
        """Возвращает сырые статусы для событий и отдельно сглаженные для надписей."""
        positions = {}
        display = {}
        by_track = {result["person"].track_id: result for result in results}
        output = []
        for person in objects:
            track_id = person.track_id
            if person.class_name != "person" or track_id is None:
                continue
            box = coordinates(person)
            if box[0] >= box[2] or box[1] >= box[3]:
                continue
            positions[track_id] = box
            raw = by_track.get(track_id, {})
            result = {"person": person}
            previous = self.positions.get(track_id)
            reliable = reliable_position(previous, box)
            for class_name in BODY_REGIONS:
                item = raw.get(class_name)
                status = raw.get(f"has_{class_name}")
                first_visible = previous is None and status is True and equipment_in_frame(item, frame_width, frame_height)
                if not (reliable or first_visible):
                    status = None
                if status is not None and not body_visible(person, item, class_name, objects, frame_width, frame_height):
                    status = None
                result[f"has_{class_name}"] = status
                result[class_name] = item if status is True else None
                shown = status
                if status is not None:
                    key = track_id, class_name
                    history = self.display_history.get(key, deque(maxlen=5))
                    history.append(status)
                    display[key] = history
                    if len(history) == history.maxlen:
                        shown = sum(history) >= 3
                result[f"display_{class_name}"] = shown
            output.append(result)
        self.positions = positions
        self.display_history = display
        return output
