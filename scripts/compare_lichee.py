"""Run two bounded board benchmarks and compare fresh observations on identical frames."""

import argparse
import base64
import zlib
import json
import subprocess
import tempfile
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]


def summarize(report):
    rows = report["observations"]
    samples = [r for r in rows if r["frame"] > report["warmup_frames"]]
    models = report["npu_models"]
    calls = {name: models.get(name, {}).get("calls", 0)
             for name in ("detector", "fire_smoke", "spill", "ppe")}
    expected = dict(detector=len(samples), fire_smoke=len(samples),
                    spill=sum(r["spill_checked"] for r in samples),
                    ppe=sum(r["ppe_crops"] for r in samples))
    if calls != expected or not samples:
        raise ValueError(f"Вызовы расходятся с журналом кадров: {calls} / {expected}")
    budget = {
        stage: round(sum(m["calls"] * m[stage + "_mean_ms"] for m in models.values()) / report["frames"], 2)
        for stage in ("shl", "bridge", "tail", "proto", "preprocess", "decode", "mask")
    }
    for stage in ("capture", "tracking", "event_processing"):
        budget[stage] = round(report["metrics"][stage]["mean_ms"], 2)
    total = report["metrics"]["total_pipeline"]["mean_ms"]
    budget["remaining"] = round(total - sum(budget.values()), 2)
    budget["total_pipeline"] = round(total, 2)
    events = {}
    first = {}
    for r in rows:
        signals = set(r["fire_smoke"])
        if r["spill_score"] is not None:
            signals.add("spill")
        signals.update(cls for cls, _ in r["tracks"])
        for _, helmet, vest in r["ppe"]:
            for name, value in (("helmet", helmet), ("vest", vest)):
                if value is not None:
                    signals.add(name if value else name + "_missing")
        for signal in sorted(signals):
            first.setdefault(signal, r["frame"])
        for name in r["events"]:
            events.setdefault(name, {"frame": r["frame"], "elapsed_s": round(r["elapsed_ms"] / 1000, 3)})
    return {
        "fps": round(report["fps"], 4), "calls": calls,
        "parts_loaded": report["context"].get("parts_loaded", {}),
        "parts_npu_calls": {role: {k.removeprefix("part_").removesuffix("_on_npu_calls"): v for k, v in m.items()
                                   if k.startswith("part_") and k.endswith("_on_npu_calls")}
                            for role, m in models.items() if role != "fire_smoke"},
        "forward_ms": {k: round(v["forward_mean_ms"], 2) for k, v in models.items()},
        "sections": {
            role: {stage: {"ms": round(m[stage + "_mean_ms"], 2),
                           "shl_ms": round(m[stage + "_shl_mean_ms"], 2),
                           "npu_calls": m[stage + "_on_npu_calls"]}
                   for stage in ("11-16", "17-21")}
            for role, m in models.items() if m["backend"].startswith("backbone+split:")
        },
        "middle_ms": {k: round(v["middle_mean_ms"], 2) for k, v in models.items()
                      if v["backend"] == "backbone+middle"},
        "middle_shl_ms": {k: round(v["middle_shl_mean_ms"], 2) for k, v in models.items()
                          if v["backend"] == "backbone+middle"},
        "ms_per_frame": budget,
        "max_ppe_crops": max(r["ppe_crops"] for r in samples),
        "median_decision_ms": round(median(r["decision_ms"] for r in samples), 2),
        "first_detection_frame": first, "first_event": events,
    }


def box_iou(a, b):
    x, y, w, h = a[2:]
    u, v, r, t = b[2:]
    inter = max(0, min(w, r) - max(x, u)) * max(0, min(h, t) - max(y, v))
    union = (w-x)*(h-y) + (r-u)*(t-v) - inter
    return inter / union if union > 0 else 0.


def agreement(left, right):
    """Agreement with iv5 on the same frames, independent of track identity."""
    classes = {}
    masks = []
    for a, b in zip(left, right, strict=True):
        if a["mask_shape"] != b["mask_shape"]:
            raise ValueError("Разные разрешения масок")
        if a["mask_bits"] or b["mask_bits"]:
            x, y = [int.from_bytes(zlib.decompress(base64.b64decode(r["mask_bits"])), "big")
                    if r["mask_bits"] else 0 for r in (a, b)]
            if x.bit_count() != a["spill_pixels"] or y.bit_count() != b["spill_pixels"]:
                raise ValueError("Повреждённая маска")
            masks.append(((x & y).bit_count() / (x | y).bit_count(), a["frame"]))
        for cls in sorted({d[0] for row in (a, b) for d in row["boxes"]}):
            x, y = [[d for d in row["boxes"] if d[0] == cls] for row in (a, b)]
            stats = classes.setdefault(cls, dict(only_A=0, only_B=0, matched=0, iou=0., delta=0.))
            pairs = sorted(((box_iou(d, e), i, j) for i, d in enumerate(x)
                            for j, e in enumerate(y)), reverse=True)
            used_a, used_b = set(), set()
            for score, i, j in pairs:
                if score < .5:
                    break
                if i not in used_a and j not in used_b:
                    used_a.add(i)
                    used_b.add(j)
                    stats["matched"] += 1
                    stats["iou"] += score
                    stats["delta"] += abs(x[i][1] - y[j][1])
            stats["only_A"] += len(x) - len(used_a)
            stats["only_B"] += len(y) - len(used_b)
    for stats in classes.values():
        for key, label in (("iou", "mean_iou"), ("delta", "mean_abs_score_delta")):
            total = stats.pop(key)
            stats[label] = round(total / stats["matched"], 6) if stats["matched"] else None
    return {"boxes": classes, "mask_frames": len(masks),
            "mask_iou_mean": round(sum(m[0] for m in masks) / len(masks), 6) if masks else None,
            "mask_iou_min": round(min(masks)[0], 6) if masks else None,
            "worst_mask_frame": min(masks)[1] if masks else None}


def compare(a, b, frames, middle=False, middle_roles=("detector", "spill", "ppe"), split=None, parts=None, baseline="off"):
    fixed = middle or bool(split) or bool(parts)
    if middle and not middle_roles:
        raise ValueError("Нет проверенных графов npu_middle")
    for mode, report in enumerate((a, b)):
        if (report["frames"] + report["warmup_frames"] != frames or
                report["context"]["adaptive_spill"] != (bool(mode) and not fixed)):
            raise ValueError("Неполный прогон или неверный режим. Проверьте длину ролика и лимит.")
        if fixed:
            expected = dict.fromkeys(("detector", "spill", "ppe"), "backbone")
            if split or parts:
                modes = ["off", "second"] if parts else (split.split(",") if mode else ["off"])
                if parts:
                    spill = report["npu_models"]["spill"]
                    if (report["context"].get("parts") != (parts if mode else baseline)
                            or spill["17-21_on_npu_calls"] != spill["calls"] or "detector" not in middle_roles):
                        raise ValueError("Не совпадает база iv5 или режим iv6")
                if "detector" in middle_roles:
                    expected["detector"] = "backbone+middle"
                expected["ppe"] = "backbone+split:" + modes[0]
                expected["spill"] = "backbone+split:" + modes[-1]
            elif mode:
                expected.update(dict.fromkeys(middle_roles, "backbone+middle"))
            expected["fire_smoke"] = "npu"
            if (report["context"].get("backends") != expected or
                    any(v["backend"] != expected[k] for k, v in report["npu_models"].items())):
                raise ValueError("Проверьте установленные графы v3 и npu_middle")
    if (a["warmup_frames"] != b["warmup_frames"] or
            any(a["context"][k] != b["context"][k] for k in ("source", "video_fps", "interval")) or
            (not fixed and {k: v["backend"] for k, v in a["npu_models"].items()} !=
             {k: v["backend"] for k, v in b["npu_models"].items()})):
        raise ValueError("Разные условия замера")
    left, right = a["observations"], b["observations"]
    if [r["frame"] for r in left] != [r["frame"] for r in right]:
        raise ValueError("Разные кадры проверки детектора")
    if fixed and any(not r["spill_checked"] for r in left + right):
        raise ValueError("В сравнении графов разливы проверяются на каждом цикле")
    result = {
        "baseline_parts": baseline if parts else None,
        "experiment": ("parts:" + parts if parts else "split:" + split if split else
                       "middle" if middle else "adaptive_spill"),
        **({"agreement": agreement(left, right)} if parts else {}),
        "middle_roles": list(middle_roles) if middle else [],
        "A": summarize(a), "B": summarize(b),
        "fps_change_percent": round(100 * (b["fps"] / a["fps"] - 1), 2),
        "different_cycles": {k: sum(x[k] != y[k] for x, y in zip(left, right))
                             for k in ("tracks", "ppe", "fire_smoke", "events")},
        "skipped_spill_positive_frames": [x["frame"] for x, y in zip(left, right)
                                           if not y["spill_checked"] and x["spill_score"] is not None],
        "spill_only_A": [x["frame"] for x, y in zip(left, right)
                         if y["spill_checked"] and x["spill_score"] is not None and y["spill_score"] is None],
        "spill_only_B": [x["frame"] for x, y in zip(left, right)
                         if x["spill_checked"] and x["spill_score"] is None and y["spill_score"] is not None],
        "changed_spill_frames": [x["frame"] for x, y in zip(left, right)
                                 if y["spill_checked"] and (x["spill_pixels"], x["spill_score"]) !=
                                 (y["spill_pixels"], y["spill_score"])],
    }
    if parts == "fast,v7,lazy" and baseline == "fast,v7":
        if result["A"]["parts_loaded"] != result["B"]["parts_loaded"]:
            raise ValueError("Разные графы A и B. Проверьте загрузку на плате.")
        for label, report in (("A", a), ("B", b)):
            # Candidate selection moves into forward in B. Compare both stages together.
            result[label]["forward_decode_ms"] = {
                role: round(m["forward_mean_ms"] + m["decode_mean_ms"], 2)
                for role, m in report["npu_models"].items()
            }
            result[label]["box_mask_npu_calls"] = {
                role: sum(v for k, v in counts.items() if k.startswith(("box", "mask")))
                for role, counts in result[label]["parts_npu_calls"].items()
            }
        result["changed_frames"] = {
            key: [x["frame"] for x, y in zip(left, right) if x[key] != y[key]]
            for key in ("boxes", "mask_bits", "spill_score", "tracks", "ppe", "fire_smoke", "events")
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("frames", type=int, nargs="?", default=45)
    parser.add_argument("--reverse", action="store_true", help="Run B before A")
    parser.add_argument("--baseline", default="off", help="A mode, e.g. fast for iv6")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--iv8", action="store_true", help="Compare installed iv7 with lazy box and mask branches")
    group.add_argument("--middle", action="store_true", help="Compare NPU layers 11-21 at fixed cadence")
    group.add_argument("--parts", help="Compare iv5 off,second against iv6 fast, all or individual graphs")
    group.add_argument("--split", help="first, second, both or two choices in PPE,spill order")
    args = parser.parse_args()
    if args.iv8:
        if args.baseline != "off":
            parser.error("--iv8 уже задаёт базовый режим fast,v7")
        args.baseline, args.parts = "fast,v7", "fast,v7,lazy"
    if args.baseline != "off" and (not args.parts or args.parts == args.baseline):
        parser.error("Нужны разные варианты --baseline и --parts")
    if args.parts in ("", "off"):
        parser.error("Укажи опытный режим, например --parts fast")
    if args.split is not None:
        modes = args.split.split(",")
        if (len(modes) not in (1, 2) or not set(modes) <= {"first", "second", "both", "off"}
                or set(modes) == {"off"}):
            parser.error("Укажите first, second, both или пару для PPE,spill, например first,off")
    video = (ROOT / args.video).resolve()
    if not video.is_file() or ROOT / "data" not in video.parents or args.frames < 19:
        parser.error("Нужен файл из data/ и минимум 19 кадров")
    active = [role for role in ("detector", "spill", "ppe")
              if (ROOT / "models/npu_middle" / role / "model_int8.bm").is_file()]
    if args.parts and ("detector" not in active or not (ROOT / "models/npu_split/spill/17-21/model_int8.bm").is_file()
                       or not (ROOT / "models/npu_parts").is_dir()):
        parser.error("Нужны detector 11–21, spill 17–21 и установка --parts")
    if args.middle and not active:
        parser.error("Сначала выполните sh deploy/lichee/install_middle.sh")
    output = ROOT / "runs/benchmark"
    output.mkdir(parents=True, exist_ok=True)
    pair = Path(tempfile.mkdtemp(prefix=video.stem + "-", dir=output))
    print("Отчёты", pair, flush=True)
    reports = {}
    for name in ("BA" if args.reverse else "AB"):
        path = pair / (name + ".json")
        cmd = ["sh", "deploy/lichee/run_board.sh", "--terminal"]
        if args.parts:
            cmd += ["--parts", args.parts if name == "B" else args.baseline]
        elif args.split:
            cmd += ["--split", args.split if name == "B" else "off"]
        elif name == "B":
            cmd.append("--middle" if args.middle else "--adaptive-spill")
        cmd += ["models/npu_board_v3", str(video.relative_to(ROOT)), str(args.frames), str(path.relative_to(ROOT))]
        print("Запуск", name, flush=True)
        subprocess.run(cmd, cwd=ROOT, check=True)
        if not path.is_file():
            raise SystemExit("Нет нового отчёта. Проверьте открытие видео и сборку Docker.")
        reports[name] = json.loads(path.read_text())
        if reports[name]["frames"] + reports[name]["warmup_frames"] != args.frames:
            raise SystemExit("Ролик закончился раньше лимита. Уменьшите число кадров.")
    stats = compare(reports["A"], reports["B"], args.frames, args.middle, active, args.split, args.parts, args.baseline)
    result = json.dumps(stats, indent=2, ensure_ascii=False)
    (pair / "comparison.json").write_text(result + "\n")
    print(result)
    print(f"A {stats['A']['fps']} FPS   B {stats['B']['fps']} FPS   {stats['fps_change_percent']:+.2f}%")
    if args.split:
        for role, requested in (("ppe", modes[0]), ("spill", modes[-1])):
            for name in "AB":
                summary = stats[name]
                calls = summary["calls"][role]
                if not calls:
                    print(name, role, "нет вызовов после прогрева")
                    continue
                print(name, role, "forward, мс", summary["forward_ms"][role], "вызовов", calls)
                for stage, section in summary["sections"][role].items():
                    hits = section["npu_calls"]
                    print(f"  {stage}  {section['ms']} мс  NPU {hits}/{calls}")
                    if name == "B" and requested in ("both", "first" if stage == "11-16" else "second") and hits < calls:
                        print("  Внимание, использован резервный CPU")
    if args.middle:
        print("NPU 11–21 в B", ", ".join(active))
        print("Слои 11–21, мс с передачей данных", stats["B"]["middle_ms"])
    if args.parts:
        for name in "AB":
            print(name, "полный forward, мс", stats[name]["forward_ms"], "вызовов", stats[name]["calls"])
        hits = stats["B"]["parts_npu_calls"]
        print("Вызовы B на NPU", hits)
        if not any(n for counts in hits.values() for n in counts.values()):
            print("Внимание, ни один новый участок не выполнился на NPU после прогрева")
        if "v7" in args.parts.split(","):
            extra = {role: {k: v for k, v in counts.items() if k in
                            ("down17", "block19", "down20", "pool10", "pool22")}
                     for role, counts in hits.items()}
            print("iv7 на NPU", extra)
            if not any(n for counts in extra.values() for n in counts.values()):
                print("Участки iv7 не выполнялись на NPU после прогрева")
        print("Совпадение с A", stats["agreement"])
        if args.iv8:
            for name in "AB":
                summary = stats[name]
                print(name, "forward + decode, мс", summary["forward_decode_ms"])
                print(name, "bridge мс/кадр", summary["ms_per_frame"]["bridge"],
                      "вызовы box и mask на NPU", summary["box_mask_npu_calls"])
                ppe = summary["parts_npu_calls"].get("ppe", {})
                if any(ppe.get(k, 0) != summary["calls"]["ppe"] for k in ("down17", "block19", "down20")):
                    print(name, "Внимание, часть PPE iv7 работала на CPU")
            print("Кадры с отличиями", stats["changed_frames"])
            if stats["A"]["calls"] != stats["B"]["calls"] or any(stats["changed_frames"].values()):
                print("Есть различия. Оставьте fast,v7 до проверки отчётов.")
    if args.middle or args.split or args.parts:
        print("Циклы с отличиями", stats["different_cycles"])
        print("Разлив только в A", stats["spill_only_A"], "только в B", stats["spill_only_B"])
    print("Отчёты", pair)


if __name__ == "__main__":
    main()
