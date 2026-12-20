import json
import logging
import shutil
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import psutil


class Benchmark:
    warmup_frames = 5

    def __init__(self):
        self.process = psutil.Process()
        self.reset()

    def reset(self):
        self.rows = []
        self.resources = []
        self.npu_calls = defaultdict(list)
        self.context = {}
        self.trace = []
        self.tracking_ms = 0.0
        self.frame_calls = []
        self.count = 0
        self.model_ms = dict(preprocess=0.0, inference=0.0, postprocess=0.0)
        psutil.cpu_percent()

    def start(self):
        self.started = time.perf_counter()
        if self.count == 0:
            self.origin = self.started
        self.tracking_ms = 0.0
        self.frame_calls = []
        self.model_ms = dict(preprocess=0.0, inference=0.0, postprocess=0.0)

    def record_model(self, speed):
        for name in self.model_ms:
            self.model_ms[name] += speed[name]

    def record_npu_call(self, role, backend, shl_ms, forward_ms, **stages):
        self.frame_calls.append((role, backend, dict(shl=shl_ms, forward=forward_ms, **stages)))

    def finish(self, capture_ms, post_ms, event_ms):
        total = (time.perf_counter() - self.started) * 1000
        row = {
            "capture": capture_ms,
            "preprocessing": self.model_ms["preprocess"],
            "inference": self.model_ms["inference"],
            "postprocessing": self.model_ms["postprocess"] + post_ms,
            "event_processing": event_ms,
            "tracking": self.tracking_ms,
        }
        row["other"] = max(0.0, total - sum(row.values()))
        row["total_pipeline"] = total
        self.count += 1
        if self.count > self.warmup_frames:
            self.rows.append(row)
            for role, backend, times in self.frame_calls:
                self.npu_calls[(role, backend)].append(times)

    def sample_resources(self):
        temperatures = psutil.sensors_temperatures()
        values = [item.current for group in temperatures.values() for item in group]
        sample = {
            "cpu_percent": psutil.cpu_percent(),
            "process_ram_mb": self.process.memory_info().rss / 1024**2,
            "system_ram_percent": psutil.virtual_memory().percent,
            "max_sensor_temperature_c": max(values) if values else None,
            "disk_free_gb": shutil.disk_usage(Path.cwd()).free / 1024**3,
            "disk_used_gb": shutil.disk_usage(Path.cwd()).used / 1024**3,
        }
        self.resources.append(sample)
        logging.getLogger("system_monitoring").info("Ресурсы: %s", sample)

    def save(self, path):
        if not self.rows:
            return
        metrics = {}
        for name in self.rows[0]:
            values = [row[name] for row in self.rows]
            metrics[name] = {
                "mean_ms": float(np.mean(values)),
                "p95_ms": float(np.percentile(values, 95)),
                "max_ms": float(np.max(values)),
            }
        report = {
            "frames": len(self.rows),
            "warmup_frames": self.warmup_frames,
            "fps": 1000 / metrics["total_pipeline"]["mean_ms"],
            "metrics": metrics,
            "resources": self.resources,
        }
        if self.context:
            report.update(context=self.context, observations=self.trace)
        if self.npu_calls:
            report["npu_models"] = {
                role: {
                    "backend": backend,
                    "calls": len(samples),
                    "forward_ms_per_frame": sum(s["forward"] for s in samples) / len(self.rows),
                    **{name + "_mean_ms": float(np.mean([s[name] for s in samples]))
                       for name in samples[0] if not name.endswith("_on_npu")},
                    **{name + "_calls": sum(s[name] for s in samples)
                       for name in samples[0] if name.endswith("_on_npu")},
                }
                for (role, backend), samples in self.npu_calls.items()
            }
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")


benchmark = Benchmark()
