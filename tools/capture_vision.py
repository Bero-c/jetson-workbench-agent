"""Capture calibration crops or separately labeled image groups on the Jetson."""

import argparse
import json
from pathlib import Path
from time import sleep
from uuid import uuid4

from workbench.config import load_config
from workbench.vision import crop_roi


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/jetson.json")
    parser.add_argument("--split", choices=["calibration", "evaluation"], required=True)
    parser.add_argument("--label", choices=["occupied", "empty", "unknown"])
    parser.add_argument("--scene", default="", help="실습 배치, 밝기, 가림 등 수동 기록")
    parser.add_argument("--groups", type=int, default=1)
    parser.add_argument("--interval", type=float, default=0.3)
    parser.add_argument("--out", type=Path, default=Path("data/local/vision"))
    args = parser.parse_args()
    if args.groups < 1 or args.interval < 0:
        parser.error("--groups는 1 이상, --interval은 0 이상입니다.")
    if args.split == "evaluation" and args.label is None:
        parser.error("evaluation 촬영에는 수동 정답 --label이 필요합니다.")

    import cv2

    config = load_config(args.config)["vision"]
    output = args.out.resolve() / args.split
    directory = output / "images"
    directory.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(config["camera"], cv2.CAP_V4L2)
    try:
        if not capture.isOpened():
            raise OSError("카메라를 열 수 없습니다.")
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, config["width"])
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, config["height"])
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        for _ in range(5):
            capture.grab()
        for _ in range(args.groups):
            group = uuid4().hex[:12]
            paths = []
            for index in range(config["samples"]):
                success, frame = capture.read()
                if not success or frame is None or not frame.size:
                    raise OSError("카메라 프레임을 읽지 못했습니다.")
                if args.split == "calibration":
                    frame = crop_roi(frame, config["roi"])
                name = f"{group}-{index + 1}.jpg"
                target = directory / name
                if not cv2.imwrite(str(target), frame):
                    raise OSError(f"이미지를 저장할 수 없습니다: {target}")
                paths.append(f"images/{name}")
                if args.interval:
                    sleep(args.interval)
            if args.split == "evaluation":
                row = {"id": group, "label": args.label, "scene": args.scene, "frames": paths}
                with (output / "labels.jsonl").open("a", encoding="utf-8", newline="\n") as stream:
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"{group}: {paths}", flush=True)
    finally:
        capture.release()


if __name__ == "__main__":
    main()
