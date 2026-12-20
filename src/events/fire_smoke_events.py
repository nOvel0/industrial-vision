"""Подтверждение событий дыма и огня по нескольким кадрам."""

import time
from collections import deque

from src.inference.types import Detection


class FireSmokeEventEngine:
    def __init__(self, n: int, m: int, cooldown_sec: float, *,
                 smoke_n: int | None = None, smoke_m: int | None = None):
        if not 1 <= n <= m:
            raise ValueError("Необходимо 1 <= n <= m")

        smoke_n = n if smoke_n is None else smoke_n
        smoke_m = m if smoke_m is None else smoke_m
        if not 1 <= smoke_n <= smoke_m:
            raise ValueError("Необходимо 1 <= smoke_n <= smoke_m")

        if cooldown_sec < 0:
            raise ValueError("cooldown_sec не может быть отрицательным")

        self.required_hits = {"smoke": smoke_n, "fire": n}
        self.cooldown_sec = cooldown_sec

        self.history = {
            "smoke": deque(maxlen=smoke_m),
            "fire": deque(maxlen=m),
        }
        self.last_event = {}
        self.confirmed_detections: list[Detection] = []

    def update(self, detections: list[Detection]) -> list[dict]:
        now = time.perf_counter()
        events = []
        self.confirmed_detections = []

        for class_name, window in self.history.items():
            objects = [
                obj
                for obj in detections
                if obj.class_name == class_name
            ]

            detected = bool(objects)
            window.append(detected)

            if not detected or len(window) < window.maxlen or sum(window) < self.required_hits[class_name]:
                continue
            self.confirmed_detections.extend(objects)

            previous = self.last_event.get(class_name)
            cooldown_finished = (
                previous is None
                or now - previous >= self.cooldown_sec
            )

            if cooldown_finished:
                best = max(objects, key=lambda obj: obj.confidence)

                events.append({
                    "event_type": f"{class_name}_detected",
                    "confidence": best.confidence,
                    "object": best,
                })

                self.last_event[class_name] = now

        return events

    def reset(self) -> None:
        for window in self.history.values():
            window.clear()

        self.last_event.clear()
        self.confirmed_detections.clear()
