"""Прогон первых 205 кадров без открытия окна; 5 кадров прогрева."""

import json

import src.main as vision


config = vision.load_config()
vision.run_pipeline(config, max_frames=205)

if not vision.benchmark.rows:
    raise RuntimeError("Нет измерений: требуется больше пяти кадров")

path = vision.PROJECT_ROOT / "runs/benchmark/pipeline.json"
report = json.loads(path.read_text(encoding="utf-8"))
report["mode"] = "headless; drawing retained, window disabled"
report["api_enabled"] = True
report["spill_enabled"] = config["spill"].get("enabled", False)
report["source"] = config["camera"]["source"]
path.write_text(json.dumps(report, indent=2), encoding="utf-8")

print("Measured frames:", report["frames"])
print("Pipeline FPS:", round(report["fps"], 2))
print("Saved:", path)
