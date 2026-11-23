#include <Servo.h>
#include <stdlib.h>
#include <string.h>

constexpr uint8_t LED_PIN = 7;
constexpr uint8_t SERVO_PIN = 9;
constexpr uint8_t LIGHT_PIN = A0;
constexpr int NEUTRAL_ANGLE = 90;

Servo signServo;
bool ledOn = false;
int signAngle = NEUTRAL_ANGLE;
char message[64];
size_t messageLength = 0;
bool messageOverflow = false;

void handleCommand(char *line) {
  // ID를 응답에 되돌려 지연된 과거 응답을 현재 명령과 구별한다.
  char *separator = strchr(line, ' ');
  if (separator == nullptr) return;
  *separator = '\0';
  const char *id = line;
  const char *command = separator + 1;
  if (strlen(id) != 8 || strspn(id, "0123456789abcdef") != 8) return;

  Serial.print(id);
  Serial.print(' ');
  if (strcmp(command, "PING") == 0) {
    Serial.println(F("PONG"));
  } else if (strcmp(command, "LIGHT") == 0) {
    Serial.print(F("LIGHT "));
    Serial.println(analogRead(LIGHT_PIN));
  } else if (strcmp(command, "STATE") == 0) {
    Serial.print(F("STATE "));
    Serial.print(ledOn ? F("ON ") : F("OFF "));
    Serial.println(signAngle);
  } else if (strcmp(command, "LED ON") == 0 || strcmp(command, "LED OFF") == 0) {
    ledOn = strcmp(command, "LED ON") == 0;
    digitalWrite(LED_PIN, ledOn ? HIGH : LOW);
    Serial.println(ledOn ? F("ACK LED ON") : F("ACK LED OFF"));
  } else if (strncmp(command, "SERVO ", 6) == 0) {
    const char *argument = command + 6;
    if (!*argument || strlen(argument) > 3 || strspn(argument, "0123456789") != strlen(argument)) {
      Serial.println(F("ERR bad_angle"));
      return;
    }
    const long angle = atol(argument);
    if (angle > 180) {
      Serial.println(F("ERR bad_angle"));
      return;
    }
    signAngle = angle;
    signServo.write(signAngle);
    Serial.print(F("ACK SERVO "));
    Serial.println(signAngle);
  } else {
    Serial.println(F("ERR unknown_command"));
  }
}

void setup() {
  Serial.begin(9600);
  pinMode(LED_PIN, OUTPUT);
  digitalWrite(LED_PIN, LOW);
  signServo.attach(SERVO_PIN);
  signServo.write(NEUTRAL_ANGLE);
  Serial.println(F("READY"));
}

void loop() {
  while (Serial.available()) {
    const char character = Serial.read();
    if (character == '\r') continue;
    if (character == '\n') {
      if (!messageOverflow && messageLength) {
        message[messageLength] = '\0';
        handleCommand(message);
      }
      messageLength = 0;
      messageOverflow = false;
    } else if (messageLength < sizeof(message) - 1 && !messageOverflow) {
      message[messageLength++] = character;
    } else {
      messageOverflow = true;
    }
  }
}
