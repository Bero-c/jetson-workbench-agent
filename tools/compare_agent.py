"""Compare baseline and tuned scores only when cases and grading rules match."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("tuned", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    base = json.loads(args.baseline.read_text(encoding="utf-8"))
    tuned = json.loads(args.tuned.read_text(encoding="utf-8"))
    for key in ("cases_sha256", "grading_config"):
        if base[key] != tuned[key]:
            parser.error(f"기준 모델과 튜닝 모델의 비교 조건이 다릅니다: {key}")
    before, after = base["summary"], tuned["summary"]
    comparison = {
        "baseline": base["tag"],
        "tuned": tuned["tag"],
        "cases": before["cases"],
        "metrics": {
            key: {
                "baseline_pct": round(before[key] * 100, 2),
                "tuned_pct": round(after[key] * 100, 2),
                "difference_pp": round((after[key] - before[key]) * 100, 2),
            }
            for key in before if key.endswith("_rate")
        },
        "turn_ms": {"baseline": before["median_turn_ms"], "tuned": after["median_turn_ms"]},
        "generation_tokens_per_s": {
            "baseline": before["mean_generation_tokens_per_s"],
            "tuned": after["mean_generation_tokens_per_s"],
        },
    }
    rendered = json.dumps(comparison, ensure_ascii=False, indent=2) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
