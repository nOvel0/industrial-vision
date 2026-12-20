from __future__ import annotations

import base64
import zlib
import logging
import time
from pathlib import Path
from collections import deque
from queue import Empty
from threading import Thread
from typing import TYPE_CHECKING

import cv2
import numpy as np
import uvicorn

from src.capture.video_capture import VideoSource
from src.config import PROJECT_ROOT, load_config
from src.monitoring.fps import FPSMeter
from src.inference.detector import Detector
from src.inference.visualization import draw_detections, draw_zone
from src.zones.geometry import point_in_polygon, polygon_to_pixels
from src.tracking.tracker import Tracker
from src.events.event_engine import ZoneEventEngine
from src.ppe.analyzer import check_ppe
from src.ppe.state import PPEState, status_text
from src.events.ppe_events import PPEEventEngine
from src.events.fire_smoke_events import FireSmokeEventEngine
from src.events.engine import EventEngine
from src.storage.event_store import EventStore
from src.monitoring.logging_setup import setup_logging
from src.inference.spill_detector import SpillDetector, SpillSchedule
from src.api import app as api
from src.monitoring.benchmark import benchmark

if TYPE_CHECKING:
    from src.api.preview import BrowserPreview
    from src.gui import VideoWindow
    from src.inference.lichee_npu import LicheeModel

logger = logging.getLogger(__name__)
camera_logger = logging.getLogger("camera_errors")
monitor_logger = logging.getLogger("system_monitoring")


def run_pipeline(
    config: dict,
    window: VideoWindow | BrowserPreview | None = None,
    *,
    max_frames: int | None = None,
    fire_npu_weights: Path | None = None,
    npu_models: dict[str, LicheeModel] | None = None,
    api_port: int = 8000,
    adaptive_spill: bool = False,
    report_path: Path | None = None,
) -> None:
    setup_logging(PROJECT_ROOT / "logs")
    benchmark.reset()
    benchmark_path = report_path or PROJECT_ROOT / "runs/benchmark/pipeline.json"

    camera_config = config["camera"]
    reconnect_sec = float(camera_config.get("reconnect_sec", 2))

    if reconnect_sec <= 0:
        raise ValueError("camera.reconnect_sec должен быть больше нуля")

    zone_id = "restricted_01"
    zone_polygon = config["zones"][zone_id]

    if len(zone_polygon) < 3:
        raise ValueError("Для зоны необходимо минимум три точки")

    model_config = config["models"]
    inference_interval = model_config.get("inference_interval", 1)
    if type(inference_interval) is not int or inference_interval < 1:
        raise ValueError("models.inference_interval должен быть целым числом от 1")

    model_path = Path(model_config["detector_path"])
    if not model_path.is_absolute():
        model_path = PROJECT_ROOT / model_path

    try:
        detector = npu_models["detector"] if npu_models is not None else Detector(
            model_path=model_path,
            confidence=float(model_config["confidence"]),
            imgsz=int(model_config["imgsz"]),
            device=str(model_config["device"]),
            classes=model_config["classes"],
        )
    except Exception:
        logger.exception("Не удалось подготовить детектор")
        raise

    tracker = Tracker(detector)

    event_config = config["events"]

    zone_events = ZoneEventEngine(
        zone_id=zone_id,
        confirmation_n=int(event_config["confirmation_n"]),
        confirmation_m=int(event_config["confirmation_m"]),
        cooldown_sec=float(event_config["cooldown_sec"]),
    )

    fps_meter = FPSMeter()

    frames_until_inference = 0
    last_frame_size = None

    ppe_config = config["ppe"]

    ppe_model_path = Path(ppe_config["model_path"])

    if not ppe_model_path.is_absolute():
        ppe_model_path = PROJECT_ROOT / ppe_model_path

    ppe_detector = npu_models["ppe"] if npu_models is not None else Detector(
        model_path=ppe_model_path,
        confidence=float(ppe_config["confidence"]),
        imgsz=int(ppe_config["imgsz"]),
        device=str(model_config["device"]),
        classes=[0, 1],
    )

    min_person_height = int(ppe_config["min_person_height"])

    if min_person_height <= 0:
        raise ValueError("ppe.min_person_height должен быть больше нуля")

    ppe_events = PPEEventEngine(
        n=int(ppe_config["confirmation_n"]),
        m=int(ppe_config["confirmation_m"]),
        cooldown_sec=float(event_config["cooldown_sec"]),
    )
    ppe_state = PPEState()

    fire_config = config["fire_smoke"]
    fire_confidence = float(fire_config["confidence"])
    smoke_confidence = float(fire_config.get("smoke_confidence", fire_confidence))
    if not (0 < fire_confidence <= 1 and 0 < smoke_confidence <= 1):
        raise ValueError("Пороги дыма и огня должны быть в диапазоне (0, 1]")
    fire_input_confidence = min(fire_confidence, smoke_confidence)
    fire_polygon = fire_config.get("polygon")

    if fire_polygon is not None and (
        not isinstance(fire_polygon, list)
        or len(fire_polygon) < 3
        or any(
            not isinstance(point, list)
            or len(point) != 2
            or not all(type(coord) in (int, float) and 0 <= coord <= 1 for coord in point)
            for point in fire_polygon
        )
    ):
        raise ValueError(
            "fire_smoke.polygon должен содержать минимум три точки [x, y] в диапазоне [0, 1]"
        )

    fire_model_path = Path(fire_config["model_path"])

    if not fire_model_path.is_absolute():
        fire_model_path = PROJECT_ROOT / fire_model_path

    if npu_models is not None:
        fire_detector = npu_models["fire_smoke"]
        fire_detector.confidence = fire_input_confidence
        fire_names = fire_detector.names
        logger.info("Загружены четыре модели TH1520. Трекинг и постобработка выполняются на CPU.")
    elif fire_npu_weights is None:
        fire_detector = Detector(
            model_path=fire_model_path,
            confidence=fire_input_confidence,
            imgsz=int(fire_config["imgsz"]),
            device=str(model_config["device"]),
            classes=[0, 1],
        )
        fire_names = fire_detector.model.names
    else:
        from src.inference.lichee_fire import SIZE, LicheeFireDetector

        if int(fire_config["imgsz"]) != SIZE:
            raise ValueError(f"NPU smoke/fire input must be {SIZE} pixels")
        fire_detector = LicheeFireDetector(fire_npu_weights, fire_input_confidence)
        fire_names = fire_detector.names
        logger.info("Модель дыма и огня загружена на NPU TH1520: %s", fire_npu_weights)

    logger.info(
        "Классы модели дыма и огня: %s",
        fire_names,
    )

    fire_events = FireSmokeEventEngine(
        n=int(fire_config["confirmation_n"]),
        m=int(fire_config["confirmation_m"]),
        smoke_n=int(fire_config.get("smoke_confirmation_n", fire_config["confirmation_n"])),
        smoke_m=int(fire_config.get("smoke_confirmation_m", fire_config["confirmation_m"])),
        cooldown_sec=float(fire_config["cooldown_sec"]),
    )

    storage_path = Path(config["storage"]["root"])

    if not storage_path.is_absolute():
        storage_path = PROJECT_ROOT / storage_path

    event_store = EventStore(storage_path)

    event_engine = EventEngine(
        camera_id=camera_config["id"],
        store=event_store,
    )

    spill_config = config["spill"]
    spill_detector = None
    if spill_config.get("enabled", False):
        spill_detector = SpillDetector(
            model_path=PROJECT_ROOT / spill_config.get("model_path", "models/spill_yolo26n-seg.pt"),
            confidence=float(spill_config.get("confidence", 0.25)),
            imgsz=int(spill_config.get("imgsz", 640)),
            device=str(model_config["device"]),
            polygon=spill_config.get("polygon"),
            npu_model=None if npu_models is None else npu_models["spill"],
        )

    spill_history = deque(
        maxlen=int(spill_config["confirmation_m"])
    )
    spill_schedule = SpillSchedule(adaptive_spill)
    last_spill_event = None

    api.storage_root = storage_path

    api.state = {
        "camera_id": camera_config["id"],
        "camera": "connecting",
        "models": "loaded",
        "fps": 0.0,
        "thresholds": {
            "detector": detector.confidence,
            "ppe": ppe_detector.confidence,
            "fire_smoke": fire_confidence,
            "smoke": smoke_confidence,
        },
        "zone_id": zone_id,
        "polygon": zone_polygon,
    }

    request = window.request if window is not None else None
    source = request.source if request is not None else camera_config["source"]
    if isinstance(source, str) and "://" not in source:
        source = str(PROJECT_ROOT / source)
    video = VideoSource(source)
    connected = False
    retry_at = 0.0
    camera_lost = False
    finished = False
    if request is not None:
        request.message = "Открываем видео…"

    server = uvicorn.Server(
        uvicorn.Config(
            api.app,
            host="127.0.0.1",
            port=api_port,
            log_config=None,
            access_log=False,
        )
    )

    api_thread = Thread(target=server.run, daemon=True)
    api_thread.start()

    logger.info("Запуск камеры %s", camera_config["id"])

    try:
        last_fps_log = time.perf_counter()
        while window is None or not window.stop.is_set():
            if window is not None and (new_request := window.request) is not request:
                video.close()
                benchmark.save(benchmark_path)
                benchmark.reset()

                request = new_request
                video = VideoSource(request.source)
                connected = camera_lost = finished = False
                retry_at = 0.0
                api.state.update(camera="connecting", fps=0.0)

            try:
                while True:
                    command, payload = api.commands.get_nowait()

                    if command == "thresholds":
                        detector.confidence = payload["detector"]
                        ppe_detector.confidence = payload["ppe"]
                        fire_confidence = payload["fire_smoke"]
                        smoke_confidence = payload.get("smoke", fire_confidence)
                        fire_detector.confidence = min(fire_confidence, smoke_confidence)

                        zone_events.reset()
                        ppe_events.reset()
                        ppe_state.reset()
                        fire_events.reset()

                        api.state["thresholds"] = {**payload, "smoke": smoke_confidence}
                        frames_until_inference = 0

                    elif command == "zone":
                        zone_polygon = payload
                        zone_events.reset()

                        api.state["polygon"] = zone_polygon
                        frames_until_inference = 0

                    logger.info("Настройки обновлены через API: %s", command)

            except Empty:
                pass

            if window is not None and finished:
                window.stop.wait(0.05)
                continue

            if not connected:
                if time.perf_counter() >= retry_at:
                    try:
                        video.open()
                    except RuntimeError as error:
                        camera_logger.error("%s", error)
                        api.state["camera"] = "disconnected"
                        api.state["fps"] = 0.0
                        if request is not None:
                            request.message = (
                                "Не удалось открыть видео. Повторная попытка…" if video.is_file
                                else "Источник недоступен. Повторное подключение…"
                            )

                        if not camera_lost:
                            event_engine.emit({
                                "event_type": "camera_stream_lost",
                            })

                            camera_lost = True

                        retry_at = time.perf_counter() + reconnect_sec

                        logger.info(
                            "Следующая попытка подключения через %.1f секунд",
                            reconnect_sec,
                        )
                    else:
                        connected = True
                        tracker.reset()
                        zone_events.reset()
                        ppe_events.reset()
                        ppe_state.reset()
                        fire_events.reset()
                        spill_history.clear()
                        last_spill_event = None
                        frames_until_inference = 0
                        last_frame_size = None
                        if report_path:
                            benchmark.context = {
                                "source": str(video.source), "adaptive_spill": adaptive_spill,
                                "backends": {k: m.backend for k, m in npu_models.items()} if npu_models else {},
                                "interval": inference_interval, "video_fps": video.cap.get(cv2.CAP_PROP_FPS),
                            }
                            mode = getattr((npu_models or {}).get("detector"), "parts_mode", None)
                            if mode:
                                benchmark.context.update(parts=mode, parts_loaded={
                                    k: sorted(m.parts.sessions) for k, m in npu_models.items() if m.parts
                                })
                        fps_meter.reset()
                        last_fps_log = time.perf_counter()

                if not connected:
                    if window is not None:
                        window.stop.wait(0.05)
                    else:
                        time.sleep(0.05)
                    continue

            benchmark.start()
            capture_started = time.perf_counter()

            try:
                frame = video.read()
            except RuntimeError as error:
                camera_logger.error("Видеопоток потерян: %s", error)
                api.state["camera"] = "disconnected"
                api.state["fps"] = 0.0
                if request is not None:
                    request.message = "Источник недоступен. Повторное подключение…"

                if not camera_lost:
                    event_engine.emit({
                        "event_type": "camera_stream_lost",
                    })

                    camera_lost = True

                video.close()
                connected = False
                retry_at = time.perf_counter() + reconnect_sec
                continue

            capture_ms = (time.perf_counter() - capture_started) * 1000

            if frame is None:
                logger.info("Чтение видеофайла завершено: конец файла или ошибка декодирования")
                if request is None:
                    break

                request.message = (
                    "Видео завершилось" if request.frame is not None
                    else "Не удалось прочитать видео"
                )
                video.close()
                api.state.update(camera="disconnected", fps=0.0)
                benchmark.save(benchmark_path)
                benchmark.reset()
                finished = True
                continue

            api.state["camera"] = "connected"

            if camera_lost:
                event_engine.emit(
                    data={
                        "event_type": "camera_stream_restored",
                    },
                    frame=frame,
                )

                camera_logger.info("Получение кадров восстановлено")
                camera_lost = False

            height, width = frame.shape[:2]
            inference_ms = post_ms = event_ms = 0.0

            # На пропущенных кадрах показываем последние результаты
            if frames_until_inference == 0 or (height, width) != last_frame_size:
                if (height, width) != last_frame_size:
                    ppe_state.reset()
                    if adaptive_spill:
                        spill_history.clear()
                frames_until_inference = inference_interval - 1
                last_frame_size = (height, width)
                evidence_frame = frame.copy()

                inference_started = time.perf_counter()

                try:
                    detections = tracker.update(frame)
                    if npu_models is not None:
                        benchmark.tracking_ms = max(
                            0.0, (time.perf_counter() - inference_started) * 1000 - sum(benchmark.model_ms.values())
                        )
                    fire_polygon_px = None

                    if fire_polygon is None:
                        fire_detections = fire_detector.predict(frame)
                    else:
                        fire_polygon_px = polygon_to_pixels(fire_polygon, width, height)
                        contour = np.array(fire_polygon_px, dtype=np.int32)
                        roi_x, roi_y, roi_width, roi_height = cv2.boundingRect(contour)
                        fire_crop = frame[roi_y:roi_y + roi_height, roi_x:roi_x + roi_width]

                        # Закрываем часть вырезанного кадра за границей зоны.
                        mask = np.zeros(fire_crop.shape[:2], dtype=np.uint8)
                        contour -= (roi_x, roi_y)
                        cv2.fillPoly(mask, [contour], 255)
                        fire_crop = cv2.bitwise_and(fire_crop, fire_crop, mask=mask)

                        fire_detections = []
                        for detection in fire_detector.predict(fire_crop):
                            # Переносим рамку на исходный кадр.
                            detection.x1 += roi_x
                            detection.x2 += roi_x
                            detection.y1 += roi_y
                            detection.y2 += roi_y
                            center = (
                                (detection.x1 + detection.x2) // 2,
                                (detection.y1 + detection.y2) // 2,
                            )
                            if point_in_polygon(center, fire_polygon_px):
                                fire_detections.append(detection)

                    check_spill = spill_detector is not None and spill_schedule.due(spill_history)
                    if check_spill:
                        spill_mask, spill_confidence = spill_detector.predict(frame)
                    elif spill_detector is None:
                        spill_mask = np.zeros(frame.shape[:2], dtype=np.uint8)
                        spill_confidence = None
                    else:
                        # The previous mask is empty. No new observation on this cycle.
                        spill_confidence = None
                    equipment = []
                    ppe_crops = 0

                    for person in detections:
                        if person.class_name != "person" or person.track_id is None:
                            continue

                        person_height = person.y2 - person.y1

                        if person_height < min_person_height:
                            continue

                        # Немного расширяем область вокруг человека.
                        padding = int(person_height * 0.10)

                        x1 = max(0, person.x1 - padding)
                        y1 = max(0, person.y1 - padding)
                        x2 = min(width, person.x2 + padding)
                        y2 = min(height, person.y2 + padding)

                        crop = frame[y1:y2, x1:x2]

                        if crop.size == 0:
                            continue

                        items = ppe_detector.predict(crop)
                        ppe_crops += 1

                        # Возвращаем координаты рамок в систему полного кадра.
                        for item in items:
                            item.x1 += x1
                            item.x2 += x1
                            item.y1 += y1
                            item.y2 += y1
                            item.track_id = person.track_id

                        equipment.extend(items)
                except Exception:
                    logger.exception("Ошибка обработки кадра моделями")
                    raise

                inference_ms = (
                    time.perf_counter() - inference_started
                ) * 1000

                event_started = time.perf_counter()

                spill_present = spill_confidence is not None
                if check_spill:
                    spill_history.append(spill_present)

                now = time.perf_counter()

                spill_confirmed = (
                    len(spill_history) == spill_history.maxlen
                    and sum(spill_history) >= int(spill_config["confirmation_n"])
                )

                spill_cooldown_finished = (
                    last_spill_event is None
                    or now - last_spill_event >= float(spill_config["cooldown_sec"])
                )

                emit_spill = spill_present and spill_confirmed and spill_cooldown_finished
                if emit_spill:
                    x, y, box_width, box_height = cv2.boundingRect(spill_mask)

                    event_engine.emit(
                        data={
                            "event_type": "spill_detected",
                            "confidence": spill_confidence,
                            "coordinates": {
                                "x": (x + box_width / 2) / width,
                                "y": (y + box_height / 2) / height,
                                "bbox": [
                                    x / width,
                                    y / height,
                                    (x + box_width) / width,
                                    (y + box_height) / height,
                                ],
                            },
                        },
                        frame=evidence_frame,
                    )

                    last_spill_event = now
                event_ms = (time.perf_counter() - event_started) * 1000
                post_started = time.perf_counter()

                ppe_results = check_ppe(
                    people=detections,
                    equipment=equipment,
                    min_person_height=min_person_height,
                    frame_height=height,
                )
                ppe_results = ppe_state.update(ppe_results, detections, width, height)

                polygon_px = polygon_to_pixels(
                    zone_polygon,
                    width,
                    height,
                )

                post_ms = (time.perf_counter() - post_started) * 1000
                event_started = time.perf_counter()

                # Собираем подтверждённые события.
                pending_events = []
                pending_events.extend(ppe_events.update(ppe_results))
                pending_events.extend(zone_events.update(detections, polygon_px))
                fire_detections = [
                    obj for obj in fire_detections
                    if obj.confidence > (smoke_confidence if obj.class_name == "smoke" else fire_confidence)
                ]
                fire_candidates = [obj.class_name for obj in fire_detections]
                if report_path and benchmark.context.get("parts"):
                    observed = [*detections, *fire_detections]
                    observed.extend(item for r in ppe_results for item in (r["helmet"], r["vest"])
                                    if item is not None)
                pending_events.extend(fire_events.update(fire_detections))
                fire_detections = fire_events.confirmed_detections

                # Находим объект события по Track ID.
                objects_by_id = {
                    obj.track_id: obj
                    for obj in detections
                    if obj.track_id is not None
                }

                for event in pending_events:
                    obj = event.get("object")

                    if obj is None:
                        obj = objects_by_id.get(event.get("track_id"))

                    event_engine.emit(
                        data=event,
                        frame=evidence_frame,
                        obj=obj,
                    )

                event_ms += (time.perf_counter() - event_started) * 1000
                if report_path:
                    benchmark.trace.append({
                        "frame": benchmark.count + 1,
                        "decision_ms": round((time.perf_counter() - benchmark.started) * 1000, 3),
                        "elapsed_ms": round((time.perf_counter() - benchmark.origin) * 1000, 3),
                        "tracks": [(obj.class_name, obj.track_id) for obj in detections],
                        "ppe_crops": ppe_crops,
                        "ppe": [(r["person"].track_id, r["has_helmet"], r["has_vest"]) for r in ppe_results],
                        "fire_smoke": fire_candidates,
                        "spill_checked": check_spill, "spill_score": spill_confidence,
                        "spill_pixels": cv2.countNonZero(spill_mask) if check_spill else None,
                        "events": (["spill_detected"] if emit_spill else []) +
                                  [event["event_type"] for event in pending_events],
                    })
                    if benchmark.context.get("parts"):
                        row = benchmark.trace[-1]
                        row["boxes"] = [(d.class_name, float(d.confidence), int(d.x1), int(d.y1),
                                         int(d.x2), int(d.y2)) for d in observed]
                        row["mask_shape"] = spill_mask.shape
                        row["mask_bits"] = (base64.b64encode(zlib.compress(np.packbits(spill_mask), 1)).decode()
                                            if row["spill_pixels"] else "")
            else:
                frames_until_inference -= 1

            overlay = frame.copy()
            overlay[spill_mask > 0] = (255, 0, 255)

            cv2.addWeighted(
                overlay,
                0.35,
                frame,
                0.65,
                0,
                dst=frame,
            )

            draw_detections(frame, detections)
            draw_detections(frame, [
                item for result in ppe_results
                for item in (result["helmet"], result["vest"]) if item is not None
            ])
            draw_detections(frame, fire_detections)
            for result in ppe_results:
                person = result["person"]

                helmet_text = status_text(result["display_helmet"])
                vest_text = status_text(result["display_vest"])

                cv2.putText(
                    frame,
                    f"Helmet: {helmet_text} | Vest: {vest_text}",
                    (person.x1, min(height - 10, person.y2 + 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 255),
                    1,
                )

            draw_zone(frame, detections, polygon_px)
            if fire_polygon_px is not None:
                cv2.polylines(
                    frame,
                    [np.array(fire_polygon_px, dtype=np.int32)],
                    isClosed=True,
                    color=(255, 160, 0),
                    thickness=1,
                )

            fps = fps_meter.tick()
            api.state["fps"] = fps
            now = time.perf_counter()

            if now - last_fps_log >= 1.0:
                monitor_logger.info(
                    "FPS обработки: %.1f | "
                    "обработка моделями: %.1f мс | "
                    "объектов: %d",
                    fps,
                    inference_ms,
                    len(detections),
                )

                benchmark.sample_resources()
                last_fps_log = now

            cv2.putText(
                frame,
                f"FPS: {fps:.1f}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2,
            )

            cv2.putText(
                frame,
                f"AI: {inference_ms:.1f} ms | Objects: {len(detections)}",
                (20, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2,
            )

            if request is not None:
                request.frame = frame
                request.message = ""

            benchmark.finish(capture_ms, post_ms, event_ms)

            if max_frames is not None and benchmark.count >= max_frames:
                break

    except KeyboardInterrupt:
        logger.info("Остановлено с клавиатуры")
    finally:
        server.should_exit = True
        api_thread.join(timeout=2)
        video.close()
        benchmark.save(benchmark_path)
        logger.info("Ресурсы освобождены")


def main() -> None:
    from src.gui import VideoWindow

    config = load_config()
    window = VideoWindow(config["camera"]["source"], PROJECT_ROOT / "data")
    window.run(lambda: run_pipeline(config, window))


if __name__ == "__main__":
    main()
