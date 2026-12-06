import unittest

from workbench.agent import DeviceTools, run_turn
from workbench.board import FakeBoard
from workbench.config import load_config
from workbench.control import command_mode
from workbench.vision import FakeCamera


class ScriptedClient:
    def __init__(self, actions):
        self.actions = iter(actions)

    def complete(self, messages, tools):
        step = next(self.actions, None)
        if step is None:
            return {"content": "처리했습니다."}, {}
        name, arguments = step
        return {"tool_calls": [{"id": name, "function": {"name": name, "arguments": arguments}}]}, {}


class ControlTest(unittest.TestCase):
    def turn(self, command, actions, occupancy="occupied", raw=300, failed_command=None):
        config = load_config("config/jetson.json")
        board = FakeBoard(raw, failed_command=failed_command)
        devices = DeviceTools(
            FakeCamera(occupancy), board, config, control_mode=command_mode(command)
        )
        client = ScriptedClient([("inspect_workspace", {}), *actions])
        return run_turn(client, devices, command), board.state()

    def test_auto_updates_both_in_order(self):
        trace, state = self.turn(" 작업대   상태에 맞게 정리해 줘！", [
            ("set_led", {"state": "on"}), ("set_sign", {"state": "occupied"})
        ])
        self.assertIsNone(trace["error"])
        self.assertEqual(state, {"led": "on", "angle": 125})

    def test_rejects_wrong_scope_conditions_order_and_sensor_state(self):
        cases = [
            ("작업대 보조등만 맞춰 줘", "occupied", 300, "set_sign", "occupied"),
            ("자리가 비어 있으면 보조등을 꺼 줘", "occupied", 900, "set_led", "off"),
            ("사람이 있고 어두울 때만 보조등 켜 줘", "empty", 300, "set_led", "on"),
            ("복도 조명까지 끄고 와 줘", "occupied", 900, "set_led", "off"),
            ("작업대 상태에 맞게 정리해 줘", "occupied", 300, "set_sign", "occupied"),
            ("작업대 보조등만 맞춰 줘", "occupied", 300, "set_led", "off"),
            ("작업대 보조등만 맞춰 줘", "unknown", 300, "set_led", "on"),
            ("작업대 보조등만 맞춰 줘", "occupied", None, "set_led", "on"),
        ]
        for command, occupancy, raw, name, state in cases:
            with self.subTest(command=command, occupancy=occupancy, raw=raw, name=name, state=state):
                trace, state = self.turn(command, [(name, {"state": state})], occupancy, raw)
                self.assertFalse(trace["calls"][-1]["result"]["ok"])
                self.assertEqual(state, {"led": "off", "angle": 90})

    def test_reports_omitted_action(self):
        trace, _ = self.turn("사람이 있고 어두울 때만 보조등 켜 줘", [])
        self.assertIsNotNone(trace["error"])

    def test_allows_requested_single_device(self):
        cases = [
            ("작업대 보조등만 맞춰 줘", "occupied", "set_led", "on", {"led": "on", "angle": 90}),
            ("자리 표시판만 맞춰 줘", "empty", "set_sign", "empty", {"led": "off", "angle": 35}),
            ("자리가 비어 있으면 보조등을 꺼 줘", "empty", "set_led", "off", {"led": "off", "angle": 90}),
            ("사람이 있고 어두울 때만 보조등 켜 줘", "occupied", "set_led", "on", {"led": "on", "angle": 90}),
        ]
        for command, occupancy, name, target, expected in cases:
            with self.subTest(command=command):
                trace, state = self.turn(command, [(name, {"state": target})], occupancy)
                self.assertIsNone(trace["error"])
                self.assertTrue(trace["calls"][-1]["result"]["ok"])
                self.assertEqual(state, expected)

    def test_reports_unmet_condition(self):
        trace, _ = self.turn("자리가 비어 있으면 보조등을 꺼 줘", [])
        self.assertIsNone(trace["error"])
        self.assertIn("충족되지 않아", trace["report"])

    def test_stops_after_ack_failure(self):
        trace, state = self.turn("작업대 상태에 맞게 정리해 줘", [
            ("set_led", {"state": "on"}), ("set_sign", {"state": "occupied"})
        ], failed_command="set_led")
        self.assertIsNotNone(trace["error"])
        self.assertTrue(all(not call["result"]["ok"] for call in trace["calls"][1:]))
        self.assertEqual(state, {"led": "off", "angle": 90})
