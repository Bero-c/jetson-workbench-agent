"""Arduino USB Serial transport. ACK confirms firmware acceptance."""

import time
from uuid import uuid4


class SerialBoard:
    def __init__(self, port, baud, timeout_s):
        import serial

        self._connection = serial.Serial(
            port, baud, timeout=min(0.15, timeout_s), write_timeout=timeout_s
        )
        self._timeout = timeout_s
        try:
            # USB 연결 시 Uno가 재부팅할 수 있다.
            time.sleep(2)
            self._connection.reset_input_buffer()
            if self._exchange("PING") != "PONG":
                raise OSError("작업대 스케치의 PONG 응답을 받지 못했습니다.")
        except Exception:
            self.close()
            raise

    def _exchange(self, command):
        request_id = uuid4().hex[:8]
        message = f"{request_id} {command}\n".encode("ascii")
        if self._connection.write(message) != len(message):
            raise OSError("Serial 명령이 일부만 전송됐습니다.")

        deadline = time.monotonic() + self._timeout
        buffer = b""
        prefix = f"{request_id} "
        while time.monotonic() < deadline:
            buffer += self._connection.read_until(b"\n", size=128)
            if not buffer.endswith(b"\n"):
                if len(buffer) > 256:
                    buffer = b""
                continue
            line = buffer.decode("ascii", errors="replace").strip()
            buffer = b""
            if not line.startswith(prefix):
                continue
            reply = line[len(prefix):]
            if reply.startswith("ERR "):
                raise OSError(reply)
            return reply
        raise TimeoutError(f"Serial 응답 시간 초과: {command}")

    def read_light(self):
        reply = self._exchange("LIGHT")
        tag, separator, raw = reply.partition(" ")
        if tag != "LIGHT" or not separator or not raw.isdecimal() or not 0 <= int(raw) <= 1023:
            raise OSError(f"잘못된 조도 응답: {reply}")
        return int(raw)

    def state(self):
        reply = self._exchange("STATE")
        parts = reply.split()
        if (
            len(parts) != 3
            or parts[0] != "STATE"
            or parts[1] not in {"ON", "OFF"}
            or not parts[2].isdecimal()
            or not 0 <= int(parts[2]) <= 180
        ):
            raise OSError(f"잘못된 상태 응답: {reply}")
        return {"led": parts[1].lower(), "angle": int(parts[2])}

    def set_led(self, state):
        command = f"LED {state.upper()}"
        reply = self._exchange(command)
        if reply != f"ACK {command}":
            raise OSError(f"잘못된 LED 응답: {reply}")
        return reply

    def set_sign(self, angle):
        command = f"SERVO {angle}"
        reply = self._exchange(command)
        if reply != f"ACK {command}":
            raise OSError(f"잘못된 상태판 응답: {reply}")
        return reply

    def close(self):
        self._connection.close()


class FakeBoard:
    def __init__(self, raw=300, initial_led="off", initial_angle=90, failed_command=None):
        self.raw = raw
        self.led = initial_led
        self.angle = initial_angle
        self.failed_command = failed_command

    def read_light(self):
        if self.raw is None:
            raise OSError("모의 조도센서 읽기 실패")
        return self.raw

    def set_led(self, state):
        if self.failed_command == "set_led":
            raise TimeoutError("모의 ACK 유실")
        self.led = state
        return f"ACK LED {state.upper()}"

    def set_sign(self, angle):
        if self.failed_command == "set_sign":
            raise TimeoutError("모의 ACK 유실")
        self.angle = angle
        return f"ACK SERVO {angle}"

    def state(self):
        return {"led": self.led, "angle": self.angle}

    def close(self):
        pass
