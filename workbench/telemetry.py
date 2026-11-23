"""Optional MQTT publisher for acknowledged device states."""

import json


class MqttStatePublisher:
    def __init__(self, host, port, topic):
        import paho.mqtt.client as mqtt

        self.topic = topic
        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
        self.client.connect(host, port, keepalive=30)
        self.client.loop_start()

    def publish(self, state):
        result = self.client.publish(
            self.topic, json.dumps(state, ensure_ascii=False), qos=1, retain=True
        )
        result.wait_for_publish(timeout=1)
        if not result.is_published():
            raise OSError("MQTT 상태 발행 확인 시간 초과")

    def close(self):
        self.client.disconnect()
        self.client.loop_stop()
