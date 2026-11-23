"""Read sensor and firmware state without sending control commands."""

import argparse
import json

from workbench.board import SerialBoard
from workbench.config import load_config
from workbench.vision import Camera


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device", choices=["camera", "arduino"])
    parser.add_argument("--config", default="config/jetson.json")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.device == "camera":
        camera = Camera(config["vision"])
        try:
            result = camera.inspect()
        finally:
            camera.close()
    else:
        board = SerialBoard(**config["serial"])
        try:
            result = {
                "light": [board.read_light() for _ in range(config["light"]["samples"])],
                "device_state": board.state(),
            }
        finally:
            board.close()
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
