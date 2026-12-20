"""Export the smoke/fire YOLOv8 head and frames for HHB on the x86 laptop."""

import argparse
import shutil
from pathlib import Path

import cv2
import numpy as np
import onnx
from ultralytics import YOLO

from src.inference.lichee_fire import SIZE, letterbox
from src.main import load_config
from src.zones.geometry import polygon_to_pixels


OUTPUT_NAMES = [f"{kind}{stride}" for stride in (8, 16, 32) for kind in ("box", "cls")]


def calibration_frames(destination, videos, polygon):
    destination.mkdir()
    for video in videos:
        capture = cv2.VideoCapture(str(video))
        try:
            count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            if not capture.isOpened() or count < 1:
                raise ValueError(f"Cannot read calibration video: {video}")
            for i in range(12):
                capture.set(cv2.CAP_PROP_POS_FRAMES, int(count * (i + .5) / 12))
                ok, frame = capture.read()
                if not ok:
                    raise ValueError(f"Cannot decode calibration frame {i + 1}: {video}")
                if polygon:
                    h, w = frame.shape[:2]
                    contour = np.array(polygon_to_pixels(polygon, w, h), dtype=np.int32)
                    x, y, w, h = cv2.boundingRect(contour)
                    mask = np.zeros((h, w), np.uint8)
                    cv2.fillPoly(mask, [contour - (x, y)], 255)
                    frame = cv2.bitwise_and(frame[y:y+h, x:x+w], frame[y:y+h, x:x+w], mask=mask)
                canvas, *_ = letterbox(frame)
                if not cv2.imwrite(str(destination / f"{video.stem}_{i:02d}.jpg"), canvas):
                    raise OSError(f"Unable to write frame from {video}")
        finally:
            capture.release()


def export(weights, output):
    temporary_weights = output / weights.name
    shutil.copyfile(weights, temporary_weights)
    model = YOLO(str(temporary_weights))
    if model.names != {0: "smoke", 1: "fire"} or model.model.model[-1].reg_max != 16:
        raise ValueError("Expected the current smoke/fire YOLOv8 detection model")
    full = Path(model.export(format="onnx", imgsz=SIZE, opset=12, simplify=False, dynamic=False))
    source = [f"/model.22/cv{branch}.{i}/cv{branch}.{i}.2/Conv_output_0"
              for i in range(3) for branch in (2, 3)]
    cut = output / "fire_smoke_hhb.onnx"
    onnx.utils.extract_model(str(full), str(cut), ["images"], source)
    model = onnx.load(cut)
    for tensor, name in zip(model.graph.output, OUTPUT_NAMES, strict=True):
        if name.startswith("cls"):
            model.graph.node.append(onnx.helper.make_node("Sigmoid", [tensor.name], [name], name=name))
        else:
            node = next(node for node in model.graph.node if tensor.name in node.output)
            node.output[list(node.output).index(tensor.name)] = name
        tensor.name = name
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, cut)
    for path in (full, temporary_weights):
        path.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("videos", type=Path, nargs="+")
    options = parser.parse_args()
    config = load_config()["fire_smoke"]
    if len({video.stem for video in options.videos}) != len(options.videos):
        parser.error("Calibration videos must have distinct filenames")
    options.output.mkdir(parents=True, exist_ok=False)
    export(Path(config["model_path"]), options.output)
    calibration_frames(options.output / "calib", options.videos, config.get("polygon"))
    print(options.output)


if __name__ == "__main__":
    main()
