"""Compare camera-only lighting decisions with camera plus light decisions on labeled scenes."""

import argparse
import json
from pathlib import Path

from tools.dataset import read_jsonl


def score(actual, expected):
    paired = list(zip(actual, expected, strict=True))
    return {
        "matching": sum(decision == goal for decision, goal in paired),
        "scenes": len(paired),
        "accuracy": sum(decision == goal for decision, goal in paired) / len(paired),
        "unnecessary_on": sum(decision == "on" and goal == "off" for decision, goal in paired),
        "missed_on": sum(decision != "on" and goal == "on" for decision, goal in paired),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenes", type=Path, help="실제 센서 관측과 수동 정답을 적은 JSONL")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    scenes = read_jsonl(args.scenes)
    if not scenes:
        parser.error("평가할 장면이 없습니다.")

    camera_only, fusion, expected = [], [], []
    for row in scenes:
        occupancy, brightness, goal = row["occupancy"], row["brightness"], row["expected_led"]
        if occupancy not in {"occupied", "empty", "unknown"} or brightness not in {"dark", "bright", "unknown"}:
            parser.error("occupancy 또는 brightness 필드가 올바르지 않습니다.")
        if goal not in {"on", "off", "hold"}:
            parser.error("expected_led는 on/off/hold 중 하나입니다.")
        camera_only.append({"occupied": "on", "empty": "off", "unknown": "hold"}[occupancy])
        if "unknown" in (occupancy, brightness):
            fusion.append("hold")
        else:
            fusion.append("on" if occupancy == "occupied" and brightness == "dark" else "off")
        expected.append(goal)

    report = {
        "scope": "같은 관측을 두 정책에 재생한 비교이며 LLM 실행 측정과 별개입니다.",
        "camera_only": score(camera_only, expected),
        "camera_plus_light": score(fusion, expected),
    }
    rendered = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
