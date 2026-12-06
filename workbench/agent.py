"""LLM tool loop and guardrails for the workbench."""

import json
from statistics import median
from time import perf_counter

from .contract import SYSTEM_PROMPT, TOOLS, is_known, observation
from .control import permitted_actions


class DeviceTools:
    def __init__(self, camera, board, config, observe_only=False, control_mode="observe"):
        self.camera = camera
        self.board = board
        self.light = config["light"]
        self.angles = {
            "occupied": config["sign"]["occupied_angle"],
            "empty": config["sign"]["empty_angle"],
        }
        self.observe_only = observe_only
        self.control_mode = control_mode

    def pending_actions(self, calls):
        if (
            self.observe_only or self.control_mode is None or not calls
            or calls[0]["name"] != "inspect_workspace" or not is_known(calls[0]["result"])
        ):
            return []
        return permitted_actions(self.control_mode, calls[0]["result"])[len(calls) - 1:]

    def run(self, call, calls):
        name, arguments = call["name"], call["arguments"]
        if name == "inspect_workspace":
            if arguments or calls:
                return {"ok": False, "error": "조회는 인자 없이 첫 단계에서 한 번만 허용됩니다."}
            return self.inspect()

        valid_states = {
            "set_led": {"on", "off"},
            "set_sign": {"occupied", "empty"},
        }
        state = arguments.get("state")
        if (
            name not in valid_states
            or set(arguments) != {"state"}
            or not isinstance(state, str)
            or state not in valid_states[name]
        ):
            return {"ok": False, "error": "허용되지 않은 함수 또는 인자"}

        if self.observe_only:
            return {"ok": False, "error": "조회 전용 모드입니다."}
        if not calls or calls[0]["name"] != "inspect_workspace" or not is_known(calls[0]["result"]):
            return {"ok": False, "error": "카메라와 밝기를 재확인하세요. 장치는 유지합니다."}
        if any(not item["result"]["ok"] for item in calls):
            return {"ok": False, "error": "앞선 함수 실패로 추가 제어를 중단했습니다."}
        if any(item["name"] == name for item in calls):
            return {"ok": False, "error": "한 요청에서 같은 장치를 다시 실행할 수 없습니다."}
        if self.control_mode is not None and self.pending_actions(calls)[:1] != [(name, state)]:
            return {"ok": False, "error": "요청 범위, 센서 조건 또는 제어 순서에 맞지 않는 호출입니다."}

        try:
            if name == "set_led":
                reply = self.board.set_led(state)
            else:
                reply = self.board.set_sign(self.angles[state])
        except (OSError, ValueError) as error:
            return {"ok": False, "error": str(error), "acknowledged": False}
        return {"ok": True, "state": state, "reply": reply}

    def inspect(self):
        errors = []
        try:
            vision = self.camera.inspect()
        except Exception as error:
            # 모델/카메라 드라이버 예외도 장치 변경을 금지하는 미확정 값으로 바꾼다.
            vision = {"occupancy": "unknown"}
            errors.append(f"camera: {error}")
        try:
            raw = round(median(self.board.read_light() for _ in range(self.light["samples"])))
        except (OSError, ValueError) as error:
            raw = None
            errors.append(f"light: {error}")

        brightness = "unknown"
        if raw is not None and raw <= self.light["dark_max"]:
            brightness = "dark"
        elif raw is not None and raw >= self.light["bright_min"]:
            brightness = "bright"
        reading = observation(vision["occupancy"], brightness, raw)
        return {"ok": True, **reading, "vision": vision, "errors": errors}


def _decode_call(raw):
    function = raw["function"]
    arguments = function.get("arguments", "{}")
    if isinstance(arguments, str):
        arguments = json.loads(arguments)
    if not isinstance(arguments, dict):
        raise ValueError("함수 인자는 JSON 객체여야 합니다.")
    call_id = raw["id"]
    if not isinstance(call_id, str) or not call_id:
        raise ValueError("함수 호출 ID가 비어 있습니다.")
    name = function["name"]
    if not isinstance(name, str) or not name:
        raise ValueError("함수 이름이 비어 있습니다.")
    return call_id, {"name": name, "arguments": arguments}


def run_turn(client, devices, command):
    start = perf_counter()
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": command},
    ]
    calls, model_reads = [], []
    report = None
    error = None

    try:
        for _ in range(5):
            response, perf = client.complete(messages, TOOLS)
            model_reads.append(perf)
            requested = response.get("tool_calls") or []
            if not requested:
                content = response.get("content")
                if not isinstance(content, str) or not content.strip():
                    raise ValueError("LLM의 최종 보고가 비어 있습니다.")
                report = content.strip()
                break
            if len(requested) != 1:
                raise ValueError("한 번에 하나의 함수만 실행할 수 있습니다.")
            if len(calls) == 3:
                raise ValueError("요청당 최대 도구 호출 횟수를 넘었습니다.")

            call_id, call = _decode_call(requested[0])
            if any(previous["id"] == call_id for previous in calls):
                raise ValueError("중복 함수 호출 ID를 받았습니다.")
            result = devices.run(call, calls)
            calls.append({"id": call_id, **call, "result": result, "elapsed_ms": (perf_counter() - start) * 1000})
            model_result = {key: value for key, value in result.items() if key != "vision"}
            messages.extend([
                {"role": "assistant", "content": response.get("content") or "", "tool_calls": [{
                    "id": call_id, "type": "function", "function": {
                        "name": call["name"], "arguments": json.dumps(call["arguments"], ensure_ascii=False)
                    }
                }]},
                {"role": "tool", "tool_call_id": call_id, "content": json.dumps(model_result, ensure_ascii=False)},
            ])
        if report is None:
            raise ValueError("정해진 단계 안에 결과 보고를 마치지 못했습니다.")
    except (RuntimeError, ValueError, KeyError, TypeError) as exc:
        error = str(exc)
        report = "요청을 끝까지 처리하지 못했습니다. 기록에서 이미 실행된 장치 명령을 확인해 주세요."

    action_acks = [
        item["elapsed_ms"] for item in calls
        if item["name"] in {"set_led", "set_sign"} and item["result"].get("reply")
    ]
    if devices.control_mode is not None and error is None:
        failed_call = any(not item["result"]["ok"] for item in calls)
        if failed_call or devices.pending_actions(calls) or (
            devices.control_mode != "observe" and not devices.observe_only and not calls
        ):
            error = "요청한 장치 제어를 모두 확인하지 못했습니다."
            report = f"{error} 확인된 장치 응답은 {len(action_acks)}건입니다."
        elif calls and calls[0]["name"] == "inspect_workspace" and not is_known(calls[0]["result"]):
            report = "카메라 또는 조도 관측을 재확인해 주세요. 장치를 유지했습니다."
        elif devices.control_mode in {"if_empty", "if_dark"} and not action_acks:
            report = "요청한 센서 조건이 충족되지 않아 장치를 유지했습니다."
    return {
        "command": command,
        "calls": calls,
        "report": report,
        "error": error,
        "model_requests": model_reads,
        "first_actuation_ack_ms": round(action_acks[0], 2) if action_acks else None,
        "last_actuation_ack_ms": round(action_acks[-1], 2) if action_acks else None,
        "turn_ms": round((perf_counter() - start) * 1000, 2),
    }
