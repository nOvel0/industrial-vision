"""Детектор объектов на основе предобученной YOLO."""

import logging
from pathlib import Path

import numpy as np
from ultralytics import YOLO

from src.inference.types import Detection
from src.monitoring.benchmark import benchmark


logger = logging.getLogger(__name__)

class Detector:
    def __init__(
            self, 
            model_path: str | Path,
            confidence: float = 0.5, 
            imgsz: int = 640, 
            device: str = "cpu", 
            classes: list[int] | None = None
    ):
        if not 0 < confidence <= 1:
            raise ValueError("Порог confidence должен быть больше 0 и не больше 1")

        if imgsz <= 0:
            raise ValueError("Размер входа модели должен быть больше нуля")

        model_path = Path(model_path)

        if not model_path.is_file():
            raise FileNotFoundError(f"Файл весов модели не найден: {model_path}")

        self.confidence = confidence
        self.imgsz = imgsz
        self.device = device
        self.classes = classes

        try:
            self.model = YOLO(str(model_path), task="detect")
        except Exception as error:
            raise RuntimeError(f"Не удалось загрузить модель: {model_path}") from error

        logger.info(
            "Модель загружена: %s | устройство: %s | confidence: %.2f",
            model_path,
            device,
            confidence,
        )

    @property
    def names(self) -> dict[int, str]:
        return self.model.names

    def predict_boxes(self, frame: np.ndarray, *, confidence: float | None = None) -> np.ndarray:
        result = self.model.predict(
            source=frame,
            conf=self.confidence if confidence is None else confidence,
            imgsz=self.imgsz,
            device=self.device,
            classes=self.classes,
            verbose=False
        )[0]

        benchmark.record_model(result.speed)
        if result.boxes is None:
            return np.empty((0, 6), dtype=np.float32)
        return result.boxes.data.cpu().numpy()

    def predict(self, frame: np.ndarray) -> list[Detection]:
        rows = self.predict_boxes(frame)
        names = self.names
        return [Detection(int(cls), str(names[int(cls)]), float(score), *map(int, (x1, y1, x2, y2)))
                for x1, y1, x2, y2, score, cls in rows]
