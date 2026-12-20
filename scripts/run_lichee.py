"""Run Industrial Vision on Lichee Pi 4A."""

import argparse
from contextlib import ExitStack
from pathlib import Path

from src.config import PROJECT_ROOT, load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", help="Video file, camera index, or stream URL")
    parser.add_argument("--max-frames", type=int)
    neck = parser.add_mutually_exclusive_group()
    neck.add_argument("--middle", action="store_true", help="Run YOLO26 layers 11-21 on TH1520")
    neck.add_argument("--parts", help="iv5 baseline (off), fast, all or a list of iv6 graphs")
    neck.add_argument("--split", help="off/first/second/both or separate PPE,spill choices")
    parser.add_argument("--adaptive-spill", action="store_true",
                        help="After a clean window, check spills every other inference cycle")
    parser.add_argument("--report", type=Path, help="Separate JSON file for a bounded benchmark")
    parser.add_argument("--api-port", type=int, default=8000)
    display = parser.add_mutually_exclusive_group()
    display.add_argument("--preview", action="store_true", help="Show annotated video in a local browser")
    display.add_argument("--desktop", action="store_true", help="Open the video window on the attached monitor")
    backends = parser.add_mutually_exclusive_group()
    backends.add_argument("--fire-npu", type=Path, help="TH1520 smoke/fire model in .bm format")
    backends.add_argument("--npu-dir", type=Path, help="TH1520 graphs for all four models")
    args = parser.parse_args()
    if args.parts is not None:
        if not args.parts:
            parser.error("Empty --parts")
        args.split = "off,second"
    if (args.middle or args.split is not None) and not args.npu_dir:
        parser.error("--middle and --split require --npu-dir")
    if args.split is not None:
        modes = args.split.split(",")
        if len(modes) not in (1, 2) or not set(modes) <= {"off", "first", "second", "both"}:
            parser.error("--split expects off/first/second/both or PPE,spill choices")
        args.split = {"ppe": modes[0], "spill": modes[-1]}
    if args.max_frames is not None and args.max_frames < 1:
        parser.error("--max-frames must be positive")
    if args.report and (not args.max_frames or args.max_frames <= 5 or not args.npu_dir):
        parser.error("--report requires --npu-dir and --max-frames greater than 5")
    if not 1 <= args.api_port <= 65535:
        parser.error("--api-port must be in 1..65535")
    config = load_config()
    if args.npu_dir and not config["spill"].get("enabled", False):
        parser.error("--npu-dir requires spill.enabled")
    if args.report:
        # Keep test snapshots and event JSON out of the application's event history.
        config["storage"]["root"] = str(args.report.parent / (args.report.stem + "-events"))
    if args.source is not None:
        config["camera"]["source"] = int(args.source) if args.source.isdecimal() else args.source
    source = config["camera"]["source"]
    if isinstance(source, str) and "://" not in source and not (PROJECT_ROOT / source).is_file():
        parser.error(f"Video does not exist: {source}")
    if args.desktop:
        from src.gui import VideoWindow

        window = VideoWindow(source, PROJECT_ROOT / "data")
        window.run(lambda: run(args, config, window))
    else:
        run(args, config)


def run(args, config, window=None):
    from src.main import run_pipeline

    with ExitStack() as stack:
        npu_models = None
        if args.npu_dir is not None:
            from src.inference.lichee_npu import LicheeModel

            middle_dir = PROJECT_ROOT / "models/npu_middle"
            active = set()
            if args.split and (middle_dir / "detector").is_dir():
                active.add("detector")  # Keep the working iv4 detector in both A and B.
            if args.middle:
                for role in ("detector", "spill", "ppe"):
                    if (middle_dir / role).is_dir():
                        active.add(role)
                        print(f"{role} — NPU 0–9 и 11–21", flush=True)
                    else:
                        print(f"{role} — backbone v3, NPU 0–9", flush=True)
                if not active:
                    raise RuntimeError("Нет проверенных графов 11–21. Выполните install_middle.sh")
            npu_models = {}
            for role, section, key, classes in (
                ("detector", "models", "detector_path", config["models"]["classes"]),
                ("ppe", "ppe", "model_path", [0, 1]),
                ("fire_smoke", "fire_smoke", "model_path", [0, 1]),
                ("spill", "spill", "model_path", None),
            ):
                settings = config[section]
                model = LicheeModel(args.npu_dir.resolve() / role, PROJECT_ROOT / settings[key],
                                    float(settings["confidence"]), int(settings["imgsz"]), classes)
                stack.callback(model.close)
                if role in active:
                    model.enable_middle(middle_dir / role)
                elif args.split and role in args.split:
                    model.enable_middle(PROJECT_ROOT / "models/npu_split" / role, args.split[role])
                if args.parts:
                    if role == "detector" and role not in active:
                        raise RuntimeError("Нужен установленный граф iv4 detector 11–21")
                    if role == "spill" and "17-21" not in model.middle.sessions:
                        raise RuntimeError("Нужен установленный граф iv5 spill 17–21")
                    model.parts_mode = args.parts
                    if role != "fire_smoke" and args.parts != "off":
                        model.enable_parts(PROJECT_ROOT / "models/npu_parts" / role, args.parts)
                npu_models[role] = model
        if args.preview:
            from src.api.app import app
            from src.api.preview import BrowserPreview

            window = BrowserPreview(config["camera"]["source"], PROJECT_ROOT / "data")
            app.mount("/preview", window.app)
            print(f"Просмотр на плате: http://127.0.0.1:{args.api_port}/preview/", flush=True)
        run_pipeline(config, window, max_frames=args.max_frames, fire_npu_weights=args.fire_npu,
                     npu_models=npu_models, api_port=args.api_port,
                     adaptive_spill=args.adaptive_spill, report_path=args.report)


if __name__ == "__main__":
    main()
