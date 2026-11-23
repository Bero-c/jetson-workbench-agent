"""Compare occupancy accuracy and timing using identical labeled image groups."""

import argparse
import json
import math
from pathlib import Path
from statistics import median
from time import perf_counter

from tools.dataset import read_jsonl
from workbench.config import load_config
from workbench.vision import PersonDetector


def latency(values):
    if not values:
        return None
    ordered = sorted(values)
    return {
        "median_ms": round(median(ordered), 2),
        "p95_ms": round(ordered[math.ceil(len(ordered) * 0.95) - 1], 2),
        "n": len(ordered),
    }


def evaluate(model_path, config, labels, manifest_directory, warmup):
    import cv2

    def load_frames(row):
        frames = []
        for name in row["frames"]:
            frame = cv2.imread(str(manifest_directory / name))
            if frame is None:
                raise OSError(f"평가 프레임 읽기 실패: {name}")
            frames.append(frame)
        return frames

    model = PersonDetector(config, model_path)
    # 워밍업을 위한 프레임 선택은 평가 측정에서 제외한다.
    if warmup:
        for row in labels:
            frames = load_frames(row)
            if model.inspect_frame(frames[0])["usable"]:
                for _ in range(warmup - 1):
                    model.inspect_frame(frames[0])
                break

    rows = []
    for row in labels:
        frames = load_frames(row)
        started = perf_counter()
        prediction = model.classify(frames)
        rows.append({
            "id": row["id"],
            "expected": row["label"],
            "scene": row.get("scene", ""),
            "group_ms": round((perf_counter() - started) * 1000, 2),
            **prediction,
        })

    model_size = Path(model_path).stat().st_size
    return {
        "file": str(model_path),
        "file_bytes": model_size,
        "groups": len(rows),
        "accuracy": sum(row["occupancy"] == row["expected"] for row in rows) / len(rows),
        "predicted_unknown": sum(row["occupancy"] == "unknown" for row in rows),
        "group_latency": latency([row["group_ms"] for row in rows]),
        "runtime_inference_latency": latency([value for row in rows for value in row["runtime_inference_ms"]]),
        "frame_wall_latency": latency([value for row in rows for value in row["frame_wall_ms"]]),
        "results": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/jetson.json")
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--model", action="append", required=True, help="정밀도=엔진경로, 반복 지정")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--out", type=Path, default=Path("runs/vision.json"))
    args = parser.parse_args()

    config = load_config(args.config)["vision"]
    labels = read_jsonl(args.labels)
    if not labels or args.warmup < 0:
        parser.error("라벨이 한 건 이상 필요하고 --warmup은 0 이상입니다.")
    for row in labels:
        if row["label"] not in {"occupied", "empty", "unknown"} or len(row["frames"]) != config["samples"]:
            parser.error("장면에는 유효한 label과 vision.samples 수만큼의 프레임이 필요합니다.")

    models = {}
    for model in args.model:
        label, separator, path = model.partition("=")
        if not separator or label in models or not label or not path:
            parser.error("--model 형식은 서로 다른 정밀도이름=모델경로입니다.")
        models[label] = path

    report = {"settings": config, "warmup_passes": args.warmup, "results": {}}
    for label, path in models.items():
        report["results"][label] = evaluate(path, config, labels, args.labels.resolve().parent, args.warmup)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        label: {key: val for key, val in result.items() if key != "results"}
        for label, result in report["results"].items()
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
