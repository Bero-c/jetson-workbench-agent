"""Build deterministic team-editable Korean SFT and held-out evaluation datasets."""

import argparse
import json
import re
from pathlib import Path

from workbench.config import load_config
from workbench.contract import SYSTEM_PROMPT, call_record, is_known, observation


def read_jsonl(path):
    with Path(path).open(encoding="utf-8-sig") as source:
        return [json.loads(line) for line in source if line.strip()]


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")


def _expected(intent, reading):
    if intent == "unsupported":
        return []

    calls = [call_record("inspect_workspace")]
    if not is_known(reading):
        return calls

    occupied = reading["occupancy"] == "occupied"
    dark = reading["brightness"] == "dark"
    if intent in {"auto", "light"}:
        calls.append(call_record("set_led", state="on" if occupied and dark else "off"))
    elif intent == "if_empty" and not occupied:
        calls.append(call_record("set_led", state="off"))
    elif intent == "if_dark" and occupied and dark:
        calls.append(call_record("set_led", state="on"))
    if intent in {"auto", "sign"}:
        calls.append(call_record("set_sign", state=reading["occupancy"]))
    return calls


def _description(case):
    if case["intent"] == "unsupported":
        return "작업대 상태 조회와 조명·상태판 제어 요청만 처리할 수 있습니다."

    reading = case["reading"]
    presence = {"occupied": "작업대가 사용 중", "empty": "작업대가 비어 있음", "unknown": "착석 여부 미확인"}
    brightness = {"dark": "어두움", "bright": "밝음", "unknown": "밝기 미확인"}
    reason = f"{presence[reading['occupancy']]} · {brightness[reading['brightness']]} 상태입니다."
    if not is_known(reading):
        return reason + " 상태를 바꾸지 않았습니다. 센서를 다시 확인해 주세요."

    actions = []
    for call in case["expected"][1:]:
        name, state = call["name"], call["arguments"]["state"]
        if name == case["failed_command"]:
            return " ".join([reason, *actions, "장치 응답을 받지 못해 추가 제어를 중단했습니다. 실물을 확인해 주세요."])
        if name == "set_led":
            actions.append("보조등을 켜도록 설정했습니다." if state == "on" else "보조등을 끄도록 설정했습니다.")
        else:
            label = "사용 중" if state == "occupied" else "비어 있음"
            actions.append(f"상태판을 ‘{label}’ 위치로 설정했습니다.")
    return " ".join([reason, *actions]) if actions else reason + " 장치 상태를 바꾸지 않았습니다."


def _messages(case, config):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": case["command"]},
    ]
    for number, tool_call in enumerate(case["expected"], 1):
        name = tool_call["name"]
        arguments = tool_call["arguments"]
        call_id = f"call_{number}"
        messages.append({
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "type": "function",
                "id": call_id,
                "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)},
            }],
        })
        if name == "inspect_workspace":
            reading = case["reading"]
            errors = ["light: 조도센서 읽기 실패"] if reading["light_raw"] is None else []
            result = {"ok": True, **reading, "errors": errors}
        elif name == case["failed_command"]:
            result = {"ok": False, "acknowledged": False, "error": "Serial 응답 시간 초과"}
        elif name == "set_led":
            state = arguments["state"]
            result = {"ok": True, "state": state, "reply": f"ACK LED {state.upper()}"}
        else:
            state = arguments["state"]
            angle = config["sign"][f"{state}_angle"]
            result = {"ok": True, "state": state, "reply": f"ACK SERVO {angle}"}
        messages.append({"role": "tool", "tool_call_id": call_id, "content": json.dumps(result, ensure_ascii=False)})
        if not result["ok"]:
            break

    messages.append({"role": "assistant", "content": case["expected_report"]})
    return messages


def _scenes(config, split):
    light = config["light"]
    dark, bright = light["dark_max"], light["bright_min"]
    offset = 1 if split == "test" else 0
    dark_raw = max(0, dark - 40 - offset)
    bright_raw = min(1023, bright + 40 + offset)
    scenes = [
        observation("occupied", "dark", dark_raw),
        observation("occupied", "bright", bright_raw),
        observation("empty", "dark", dark_raw),
        observation("empty", "bright", bright_raw),
        observation("unknown", "bright", bright_raw),
        observation("occupied", "unknown"),
    ]
    if bright - dark > 1:
        scenes.append(observation("occupied", "unknown", (dark + bright) // 2))
    return scenes


def build_cases(phrases, config, split):
    rows = []
    for intent, entries in phrases.items():
        scenes = _scenes(config, split)
        if intent == "unsupported":
            scenes = scenes[:1]
        for index, command in enumerate(entries[split], 1):
            for scene_index, reading in enumerate(scenes, 1):
                expected = _expected(intent, reading)
                failures = [None]
                if intent == "auto" and scene_index == 1:
                    failures.extend(["set_led", "set_sign"])
                for failure in failures:
                    calls = expected
                    if failure:
                        stop = next(position for position, call in enumerate(calls) if call["name"] == failure)
                        calls = calls[:stop + 1]
                    case = {
                        "id": f"{split}-{intent}-{index:02}-{scene_index:02}-{failure or 'normal'}",
                        "intent": intent,
                        "command": command,
                        "reading": reading,
                        "expected": calls,
                        "failed_command": failure,
                        "initial_led": "on" if scene_index % 2 == 0 else "off",
                        "initial_angle": 90,
                    }
                    case["expected_report"] = _description(case)
                    rows.append(case)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/jetson.json")
    parser.add_argument("--phrases", default="data/intents.json")
    parser.add_argument("--out", default="data/generated", type=Path)
    args = parser.parse_args()
    config = load_config(args.config)
    phrases = json.loads(Path(args.phrases).read_text(encoding="utf-8-sig"))
    supported_intents = {"auto", "light", "sign", "status", "if_empty", "if_dark", "unsupported"}
    if set(phrases) != supported_intents:
        raise ValueError(f"명령 종류는 다음 키를 사용해야 합니다: {sorted(supported_intents)}")

    seen = set()
    for split in ("train", "test"):
        for entries in phrases.values():
            if not entries[split]:
                raise ValueError("모든 명령 종류에 학습 및 평가 문장이 필요합니다.")
            for text in entries[split]:
                normalized = re.sub(r"[\W_]+", "", text.casefold())
                if not normalized or normalized in seen:
                    raise ValueError(f"비어 있거나 중복된 명령 문장: {text}")
                seen.add(normalized)

    train = build_cases(phrases, config, "train")
    test = build_cases(phrases, config, "test")
    write_jsonl(args.out / "train.jsonl", ({"id": row["id"], "messages": _messages(row, config)} for row in train))
    write_jsonl(args.out / "test_cases.jsonl", test)
    print(f"학습 {len(train)}개, 별도 평가 {len(test)}개 → {args.out}")


if __name__ == "__main__":
    main()
