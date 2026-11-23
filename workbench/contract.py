"""Shared prompts, function schemas and observations for runtime and training."""

SYSTEM_PROMPT = (
    "너는 공용 작업대 한 자리의 한국어 안내 에이전트다. "
    "작업대 상태 조회나 조정 요청에는 먼저 inspect_workspace를 한 번 호출한다. "
    "센서 값과 함수 결과만 근거로 판단한다. 카메라 또는 밝기 값이 unknown이면 "
    "장치를 유지하고 재확인이 필요하다고 알린다. 상태만 묻는 요청에는 제어하지 않는다. "
    "사용자 요청 범위 안에서만 제어한다. 조명 조정 시 occupied이고 dark면 LED를 on, "
    "자리가 empty이거나 bright면 off로 맞춘다. 상태판 조정 시 occupied 또는 empty를 "
    "카메라 결과와 맞춘다. 사용자가 조건을 명시했고 그 조건이 맞지 않으면 해당 동작을 하지 않는다. "
    "조명과 상태판을 모두 조정할 때는 LED, 상태판 순으로 한 함수씩 호출한다. "
    "기존 상태와 같아도 요청한 목표 상태를 함수로 보낸다. "
    "LED나 상태판 호출은 각각 최대 한 번이며, 제어가 실패하면 추가 제어를 하지 않는다. "
    "실행한 동작과 그 이유 및 실패를 짧은 한국어로 알린다. 범위 밖 요청은 도구 없이 안내한다."
)


def _tool(name, description, properties):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": list(properties),
                "additionalProperties": False,
            },
        },
    }


TOOLS = [
    _tool(
        "inspect_workspace",
        "카메라로 작업대 한 자리의 사용 여부를 인식하고 조도센서로 주변 밝기를 읽는다.",
        {},
    ),
    _tool(
        "set_led",
        "작업대 보조 조명의 목표 상태를 Arduino에 전달한다.",
        {"state": {"type": "string", "enum": ["on", "off"]}},
    ),
    _tool(
        "set_sign",
        "작업대의 사용 상태를 가리키도록 서보 상태판을 움직인다.",
        {"state": {"type": "string", "enum": ["occupied", "empty"]}},
    ),
]


def observation(occupancy, brightness, light_raw=None):
    return {
        "occupancy": occupancy,
        "brightness": brightness,
        "light_raw": light_raw,
    }


def is_known(reading):
    return (
        reading is not None
        and reading.get("occupancy") in {"occupied", "empty"}
        and reading.get("brightness") in {"bright", "dark"}
    )


def call_record(name, **arguments):
    return {"name": name, "arguments": arguments}
