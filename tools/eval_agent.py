"""Evaluate complete tool sequences and mock device results against held-out cases."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, median

from tools.dataset import read_jsonl
from workbench.agent import DeviceTools, run_turn
from workbench.board import FakeBoard
from workbench.config import load_config
from workbench.llm import LlamaClient
from workbench.vision import FakeCamera


def case_result(client, config, case):
    board = FakeBoard(
        case["reading"]["light_raw"],
        case["initial_led"],
        case["initial_angle"],
        case["failed_command"],
    )
    camera = FakeCamera(case["reading"]["occupancy"])
    # Measure the model's attempted sequence on a mock board under the original protocol.
    trace = run_turn(client, DeviceTools(camera, board, config, control_mode=None), case["command"])
    actual = [{"name": call["name"], "arguments": call["arguments"]} for call in trace["calls"]]
    expected = case["expected"]
    expected_state = {"led": case["initial_led"], "angle": case["initial_angle"]}
    for call in expected:
        name = call["name"]
        if name == case["failed_command"]:
            break
        if name == "set_led":
            expected_state["led"] = call["arguments"]["state"]
        elif name == "set_sign":
            expected_state["angle"] = config["sign"][call["arguments"]["state"] + "_angle"]

    outcome_matches = [call["result"]["ok"] for call in trace["calls"]] == [
        call["name"] != case["failed_command"] for call in expected
    ]
    return {
        "id": case["id"],
        "intent": case["intent"],
        "reading": case["reading"],
        "first_call_correct": actual[:1] == expected[:1],
        "tool_sequence_correct": actual == expected,
        "device_state_correct": board.state() == expected_state,
        "tool_outcomes_correct": outcome_matches,
        "run_completed": trace["error"] is None,
        "expected": expected,
        "expected_state": expected_state,
        "state": board.state(),
        "expected_report": case["expected_report"],
        "trace": trace,
    }


def summarize(results):
    completed = [row for row in results if row["run_completed"]]
    rates = [
        perf["generation_tokens_per_s"]
        for row in completed
        for perf in row["trace"]["model_requests"]
        if perf["generation_tokens_per_s"] is not None
    ]
    keys = ["first_call_correct", "tool_sequence_correct", "device_state_correct", "tool_outcomes_correct"]
    return {
        "cases": len(results),
        "completed": len(completed),
        **{key + "_rate": sum(row["run_completed"] and row[key] for row in results) / len(results) for key in keys},
        "end_to_end_rate": sum(row["run_completed"] and all(row[key] for key in keys) for row in results) / len(results),
        "median_turn_ms": median(row["trace"]["turn_ms"] for row in completed) if completed else None,
        "mean_generation_tokens_per_s": mean(rates) if rates else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/jetson.json")
    parser.add_argument("--cases", default="data/generated/test_cases.jsonl", type=Path)
    parser.add_argument("--tag", required=True, help="예: base-q8 또는 tuned-q8")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--limit", type=int, help="빠른 점검은 일부 사례만 사용")
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit은 양수입니다.")

    config = load_config(args.config)
    cases = read_jsonl(args.cases)[:args.limit]
    if not cases:
        parser.error("평가 사례가 없습니다.")
    args.out.parent.mkdir(parents=True, exist_ok=True)

    client = LlamaClient(**config["llm"])
    try:
        results = []
        for index, case in enumerate(cases, 1):
            row = case_result(client, config, case)
            results.append(row)
            print(f"{index}/{len(cases)} {row['id']} tools={row['tool_sequence_correct']} state={row['device_state_correct']}", flush=True)
            if index == 1 and not row["trace"]["model_requests"]:
                raise RuntimeError(row["trace"]["error"] or "llama-server 첫 요청에 실패했습니다.")
    finally:
        client.close()

    encoded_cases = json.dumps(cases, sort_keys=True, ensure_ascii=False).encode()
    grading_config = {key: config[key] for key in ("light", "sign")}
    payload = {
        "tag": args.tag,
        "cases_sha256": hashlib.sha256(encoded_cases).hexdigest(),
        "grading_config": grading_config,
        "summary": summarize(results),
        "results": results,
    }
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    csv_path = args.out.with_name(args.out.stem + "-report-review.csv")
    with csv_path.open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["id", "명령", "기대 보고", "모델 실제 보고", "센서·장치 결과와 일치(O/X)", "비고"])
        for row in results:
            writer.writerow([row["id"], row["trace"]["command"], row["expected_report"], row["trace"]["report"], "", ""])
    print(json.dumps(payload["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
