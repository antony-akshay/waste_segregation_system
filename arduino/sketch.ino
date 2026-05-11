#include <Servo.h>

#define STEP_PIN 2
#define DIR_PIN 3
#define ENA_PIN 4

#define METAL_SENSOR_PIN 7

#define PAPER_SERVO_PIN 9
#define PLASTIC_SERVO_PIN 10

Servo paperServo;
Servo plasticServo;

// tune this value
const unsigned long TRAVEL_TIME_MS = 2500;

// metal sensor settings
const int METAL_ACTIVE_STATE = LOW;   // change to HIGH if your sensor gives HIGH on metal
const unsigned long METAL_COOLDOWN_MS = 2500;

const int SERVO_HOME = 130;
const int PAPER_HOME = 110;

const int PAPER_PUSH = 180;
const int PLASTIC_PUSH = 60;
const unsigned long SERVO_HOLD_MS = 500;

const int MAX_EVENTS = 10;

struct SortEvent {
  char type;                 // 'A' = paper, 'P' = plastic, 'M' = metal
  unsigned long triggerTime;
  bool active;
};

SortEvent events[MAX_EVENTS];

unsigned long lastStepMicros = 0;
const unsigned long STEP_DELAY_US = 800;

unsigned long lastMetalTime = 0;

String serialBuffer = "";

void setup() {
  Serial.begin(9600);

  pinMode(STEP_PIN, OUTPUT);
  pinMode(DIR_PIN, OUTPUT);
  pinMode(ENA_PIN, OUTPUT);

  pinMode(METAL_SENSOR_PIN, INPUT_PULLUP);

  digitalWrite(DIR_PIN, HIGH);
  digitalWrite(ENA_PIN, LOW);

  paperServo.attach(PAPER_SERVO_PIN);
  plasticServo.attach(PLASTIC_SERVO_PIN);

  paperServo.write(PAPER_HOME);
  plasticServo.write(SERVO_HOME);

  for (int i = 0; i < MAX_EVENTS; i++) {
    events[i].active = false;
  }

  Serial.println("SYSTEM_READY");
}

void loop() {
  runConveyor();
  readPiSerial();
  checkMetalSensor();
  processSortEvents();
}

void runConveyor() {
  unsigned long now = micros();

  if (now - lastStepMicros >= STEP_DELAY_US) {
    lastStepMicros = now;

    digitalWrite(STEP_PIN, HIGH);
    delayMicroseconds(2500);
    digitalWrite(STEP_PIN, LOW);
  }
}

void addSortEvent(char type) {
  for (int i = 0; i < MAX_EVENTS; i++) {
    if (!events[i].active) {
      events[i].type = type;
      events[i].triggerTime = millis() + TRAVEL_TIME_MS;
      events[i].active = true;

      Serial.print("ADDED: ");
      Serial.println(type);
      return;
    }
  }

  Serial.println("QUEUE_FULL");
}

void checkMetalSensor() {
  int metalState = digitalRead(METAL_SENSOR_PIN);
  unsigned long now = millis();

  if (metalState == METAL_ACTIVE_STATE && now - lastMetalTime > METAL_COOLDOWN_MS) {
    lastMetalTime = now;

    addSortEvent('M');

    // tells Raspberry Pi to ignore this object
    Serial.println("METAL_DETECTED");
  }
}

void readPiSerial() {
  while (Serial.available()) {
    char c = Serial.read();

    if (c == '\n') {
      serialBuffer.trim();

      if (serialBuffer == "PAPER") {
        addSortEvent('A');
      } 
      else if (serialBuffer == "PLASTIC") {
        addSortEvent('P');
      }

      serialBuffer = "";
    } 
    else {
      serialBuffer += c;
    }
  }
}

void processSortEvents() {
  unsigned long now = millis();

  for (int i = 0; i < MAX_EVENTS; i++) {
    if (events[i].active && now >= events[i].triggerTime) {
      char item = events[i].type;
      events[i].active = false;

      if (item == 'A') {
        sortPaper();
      } 
      else if (item == 'P') {
        sortPlastic();
      } 
      else if (item == 'M') {
        Serial.println("METAL_PASS_STRAIGHT");
      }
    }
  }
}

void waitWithConveyor(unsigned long durationMs) {
  unsigned long start = millis();

  while (millis() - start < durationMs) {
    runConveyor();
  }
}

void sortPaper() {
  Serial.println("SORTING_PAPER");

  paperServo.write(PAPER_PUSH);
  waitWithConveyor(SERVO_HOLD_MS);
  paperServo.write(PAPER_HOME);
}

void sortPlastic() {
  Serial.println("SORTING_PLASTIC");

  plasticServo.write(PLASTIC_PUSH);
  waitWithConveyor(SERVO_HOLD_MS);
  plasticServo.write(SERVO_HOME);
}