"""Interactive entry point for real and simulated workbench devices."""

import argparse
import json
import sys
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path

from .agent import DeviceTools, run_turn
from .board import FakeBoard, SerialBoard
from .config import load_config
from .control import command_mode
from .llm import LlamaClient
from .vision import Camera, FakeCamera


def main():
    parser = argparse.ArgumentParser(description="Jetson 공유 작업대 에이전트")
    parser.add_argument("--config", default="config/jetson.json")
    parser.add_argument("--command", help="명령 한 건만 처리")
    parser.add_argument("--observe", action="store_true", help="장치 변경을 금지")
    parser.add_argument("--fake", action="store_true", help="센서·Arduino 모의 장치 모드")
    parser.add_argument("--fake-occupancy", choices=["occupied", "empty", "unknown"], default="occupied")
    parser.add_argument("--fake-light", type=int, default=300)
    parser.add_argument("--log", type=Path, default=Path("runs/agent.jsonl"))
    parser.add_argument("--mqtt-host", help="선택 사항: 팀 MQTT 브로커 주소")
    parser.add_argument("--mqtt-port", type=int, default=1883)
    parser.add_argument("--mqtt-topic", default="workbench/state")
    args = parser.parse_args()
    if not 0 <= args.fake_light <= 1023:
        parser.error("--fake-light는 0~1023 범위의 ADC 값입니다.")

    try:
        config = load_config(args.config)
        with ExitStack() as resources:
            llm = LlamaClient(**config["llm"])
            resources.callback(llm.close)

            camera = FakeCamera(args.fake_occupancy) if args.fake else Camera(config["vision"])
            resources.callback(camera.close)
            board = FakeBoard(raw=args.fake_light) if args.fake else SerialBoard(**config["serial"])
            resources.callback(board.close)

            mqtt = None
            if args.mqtt_host:
                from .telemetry import MqttStatePublisher

                try:
                    mqtt = MqttStatePublisher(args.mqtt_host, args.mqtt_port, args.mqtt_topic)
                    resources.callback(mqtt.close)
                except (OSError, ValueError) as error:
                    print(f"MQTT 시작 실패: {error}", file=sys.stderr)

            args.log.parent.mkdir(parents=True, exist_ok=True)
            log = resources.enter_context(args.log.open("a", encoding="utf-8"))
            while True:
                if args.command is None:
                    try:
                        command = input("작업대 명령> ").strip()
                    except EOFError:
                        return 0
                    if command in {"/quit", "/exit"}:
                        return 0
                    if not command:
                        continue
                else:
                    command = args.command.strip()

                observe = args.observe or command == "/status"
                if command == "/status":
                    command = "지금 작업대 상태만 알려 줘."
                if not command or len(command) > 600:
                    print("명령은 1~600자여야 합니다.", file=sys.stderr)
                    if args.command is not None:
                        return 2
                    continue

                mode = "observe" if observe else command_mode(command)
                devices = DeviceTools(camera, board, config, observe_only=observe, control_mode=mode)
                trace = run_turn(llm, devices, command)
                trace["timestamp"] = datetime.now(timezone.utc).isoformat()
                trace["fake"] = args.fake
                trace["observe_only"] = mode == "observe"
                trace["control_mode"] = mode
                for item in trace["calls"]:
                    print(f"{item['name']} {item['arguments']} → {item['result']}")
                print(trace["report"])
                if trace["error"]:
                    print(trace["error"], file=sys.stderr)
                trace["device_state"] = None
                try:
                    trace["device_state"] = board.state()
                except OSError as error:
                    trace["state_error"] = str(error)
                log.write(json.dumps(trace, ensure_ascii=False) + "\n")
                log.flush()

                if mqtt is not None and trace["device_state"] is not None and trace["last_actuation_ack_ms"] is not None:
                    try:
                        mqtt.publish({**trace["device_state"], "timestamp": trace["timestamp"], "fake": args.fake})
                    except (OSError, RuntimeError, ValueError) as error:
                        print(f"MQTT 발행 실패: {error}", file=sys.stderr)
                if args.command is not None:
                    failed = trace["error"] or any(not call["result"]["ok"] for call in trace["calls"])
                    return 1 if failed else 0
    except (KeyError, OSError, ValueError, RuntimeError) as error:
        print(f"실행 오류: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
