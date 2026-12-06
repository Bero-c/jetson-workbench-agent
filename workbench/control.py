"""Explicit command phrases that authorize changes to the workbench."""

COMMAND_MODES = {
    "작업대 상태에 맞게 정리해 줘": "auto",
    "자리 상태에 맞춰 조명과 표시판을 정돈해 줘": "auto",
    "작업대 보조등만 맞춰 줘": "light",
    "조명만 알맞게 조정해 줘": "light",
    "자리 표시판만 맞춰 줘": "sign",
    "자리가 비어 있으면 보조등을 꺼 줘": "if_empty",
    "사람이 있고 어두울 때만 보조등 켜 줘": "if_dark",
}


def command_mode(command):
    normalized = " ".join(command.split()).rstrip(".?!。？！").rstrip()
    return COMMAND_MODES.get(normalized, "observe")


def permitted_actions(mode, reading):
    occupancy = reading["occupancy"]
    occupied_dark = occupancy == "occupied" and reading["brightness"] == "dark"
    led = "on" if occupied_dark else "off"
    if mode == "auto":
        return [("set_led", led), ("set_sign", occupancy)]
    if mode == "light":
        return [("set_led", led)]
    if mode == "sign":
        return [("set_sign", occupancy)]
    if mode == "if_empty" and occupancy == "empty":
        return [("set_led", "off")]
    if mode == "if_dark" and occupied_dark:
        return [("set_led", "on")]
    return []
