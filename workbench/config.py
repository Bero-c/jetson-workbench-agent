"""Configuration validation shared by command-line applications."""

import json
from pathlib import Path


def load_config(path):
    config = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    light, sign, vision = config["light"], config["sign"], config["vision"]
    if not 0 <= light["dark_max"] < light["bright_min"] <= 1023:
        raise ValueError("조도 경계는 0 <= dark_max < bright_min <= 1023 이어야 합니다.")
    if not isinstance(light["samples"], int) or light["samples"] < 1:
        raise ValueError("조도 표본 수는 양의 정수여야 합니다.")
    angles = [sign["occupied_angle"], sign["empty_angle"]]
    if any(type(angle) is not int or not 0 <= angle <= 180 for angle in angles) or angles[0] == angles[1]:
        raise ValueError("서보 위치는 서로 다른 0~180도 정수여야 합니다.")
    x0, y0, x1, y1 = vision["roi"]
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
        raise ValueError("ROI 순서는 [left, top, right, bottom]이며 좌표는 0~1입니다.")
    if not 0 < vision["weak_person_conf"] < vision["person_conf"] <= 1:
        raise ValueError("사람 검출 경계 순서는 0 < weak_person_conf < person_conf <= 1입니다.")
    if not isinstance(vision["samples"], int) or vision["samples"] < 1:
        raise ValueError("카메라 표본 수는 양의 정수여야 합니다.")
    return config
