#include <Arduino.h>
#include <LiquidCrystal_I2C.h>
#include <Wire.h>
#include <cstdio>
#include <cstring>

#include "firmware_logic.h"

using actuator_firmware::Assessment;
using actuator_firmware::Monitor;

static constexpr int kGreenLed = 25;
static constexpr int kYellowLed = 26;
static constexpr int kRedLed = 27;
static constexpr int kVibrationInput = 32;
static constexpr int kCurrentInput = 33;
static constexpr int kTemperatureInput = 34;
static constexpr float kAdcMaximum = 4095.0f;
static constexpr unsigned long kPlaybackIntervalMs = 250;

Monitor monitor;
LiquidCrystal_I2C lcd(0x27, 20, 4);
int selectedScenario = 0;
int currentCycle = 0;
bool autoPlayback = true;
bool manualSensorMode = false;
bool previousManualTemperatureAvailable = false;
bool manualBaselineAvailable = false;
float manualHealthyBaseline[actuator_model::kRawFeatureCount];
float previousManualTemperature = 0.0f;
unsigned long lastPlaybackMs = 0;

struct SensorInputs {
  float vibration_level;
  float current_a;
  float temperature_c;
};

float mapControl(int pin, float minimum, float maximum) {
  const float normalized = static_cast<float>(analogRead(pin)) / kAdcMaximum;
  return minimum + (maximum - minimum) * normalized;
}

SensorInputs readManualSensors() {
  SensorInputs inputs;
  inputs.vibration_level = mapControl(kVibrationInput, 0.0f, 1.0f);
  inputs.current_a = mapControl(kCurrentInput, 0.8f, 2.2f);
  inputs.temperature_c = mapControl(kTemperatureInput, 20.0f, 80.0f);
  return inputs;
}

void showRisk(const char* risk) {
  digitalWrite(kGreenLed, LOW);
  digitalWrite(kYellowLed, LOW);
  digitalWrite(kRedLed, LOW);
  if (strcmp(risk, "LOW") == 0) digitalWrite(kGreenLed, HIGH);
  else if (strcmp(risk, "MEDIUM") == 0) digitalWrite(kYellowLed, HIGH);
  else if (strcmp(risk, "HIGH") == 0) digitalWrite(kRedLed, HIGH);
}

void writeLcdLine(int row, const char* text) {
  lcd.setCursor(0, row);
  for (int column = 0; column < 20; ++column) {
    lcd.print(text[column] == '\0' ? ' ' : text[column]);
    if (text[column] == '\0') {
      for (++column; column < 20; ++column) lcd.print(' ');
      break;
    }
  }
}

const char* rulDisplay(const Assessment& result, char* buffer, size_t size) {
  if (strcmp(result.rul_status, "AVAILABLE") == 0 && isfinite(result.rul_cycles)) {
    snprintf(buffer, size, "RUL:%.1f cycles", result.rul_cycles);
  } else if (strcmp(result.rul_status, "INSUFFICIENT_DATA") == 0) {
    snprintf(buffer, size, "RUL:NEED HISTORY");
  } else if (strcmp(result.rul_status, "FLAT_TREND") == 0) {
    snprintf(buffer, size, "RUL:FLAT TREND");
  } else if (strcmp(result.rul_status, "IMPROVING_TREND") == 0) {
    snprintf(buffer, size, "RUL:IMPROVING");
  } else if (strcmp(result.rul_status, "LOW_CONFIDENCE") == 0) {
    snprintf(buffer, size, "RUL:LOW CONFIDENCE");
  } else if (strcmp(result.rul_status, "ALREADY_FAILED") == 0) {
    snprintf(buffer, size, "RUL:FAILED (0)");
  } else {
    snprintf(buffer, size, "RUL:UNAVAILABLE");
  }
  return buffer;
}

void updateDisplay(const Assessment& result) {
  char line[21];
  snprintf(line, sizeof(line), "%c:%-12.12s C%03d", manualSensorMode ? 'M' : 'A',
           actuator_firmware::kScenarios[selectedScenario].name, currentCycle);
  writeLcdLine(0, line);
  snprintf(line, sizeof(line), "FAULT:%s", actuator_model::kFaultLabels[result.fault]);
  writeLcdLine(1, line);
  snprintf(line, sizeof(line), "H:%5.1f%% R:%s", result.health, result.risk);
  writeLcdLine(2, line);
  rulDisplay(result, line, sizeof(line));
  writeLcdLine(3, line);
}

void testRiskLeds() {
  Serial.println("LED self-test: LOW, MEDIUM, HIGH");
  showRisk("LOW"); delay(250);
  showRisk("MEDIUM"); delay(250);
  showRisk("HIGH"); delay(250);
  digitalWrite(kGreenLed, LOW);
  digitalWrite(kYellowLed, LOW);
  digitalWrite(kRedLed, LOW);
}

void printNumberOrNull(double value, int digits = 4) {
  if (isfinite(value)) Serial.print(value, digits);
  else Serial.print("null");
}

void printHelp() {
  Serial.println("Commands: 0=healthy, 1=bearing_wear, 2=imbalance, 3=misalignment");
  Serial.println("          m=toggle MANUAL SENSOR MODE, n=next cycle");
  Serial.println("          a=toggle playback, r=restart, c=commission verified healthy controls, h=help");
  Serial.println("AUTO: simulator profiles use their known healthy starting reference.");
  Serial.println("MANUAL: VIBRATION(GPIO32), CURRENT(GPIO33), TEMPERATURE(GPIO34) controls");
  Serial.println("        update live values; scenario 0-3 selects spectral template only.");
  Serial.println("The controls are an inference demo, not physical vibration/FFT simulation.");
}

void emitCycle() {
  if (currentCycle >= actuator_firmware::kScenarioCycles) {
    autoPlayback = false;
    Serial.println("Scenario complete; select 0-3 or press r to restart.");
    return;
  }
  float features[actuator_model::kFeatureCount];
  SensorInputs inputs;
  if (manualSensorMode) {
    if (actuator_model::kUsesHealthyBaseline && !manualBaselineAvailable) {
      Serial.println("Manual classification needs a healthy baseline: set verified healthy controls, then press c.");
      writeLcdLine(1, "NEED HEALTHY BASELINE");
      writeLcdLine(2, "VERIFY THEN PRESS C");
      autoPlayback = false;
      return;
    }
    inputs = readManualSensors();
    actuator_firmware::manual_sensor_features(
        selectedScenario, currentCycle, inputs.vibration_level, inputs.current_a,
        inputs.temperature_c, previousManualTemperature,
        previousManualTemperatureAvailable, features,
        manualBaselineAvailable ? manualHealthyBaseline : NULL);
    previousManualTemperature = inputs.temperature_c;
    previousManualTemperatureAvailable = true;
  } else {
    actuator_firmware::scenario_features(selectedScenario, currentCycle, features);
    inputs.vibration_level = actuator_firmware::clamp01(
        (features[actuator_model::VIB_RMS] - 0.08f) / 0.45f);
    inputs.current_a = features[actuator_model::CURRENT_MEAN];
    inputs.temperature_c = features[actuator_model::TEMPERATURE];
  }
  Assessment result;
  if (!monitor.process(features, actuator_model::kFeatureCount, currentCycle, &result)) {
    Serial.println("{\"error\":\"inference rejected\"}");
    autoPlayback = false;
    return;
  }
  showRisk(result.risk);
  updateDisplay(result);
  Serial.print("{\"mode\":\""); Serial.print(manualSensorMode ? "manual" : "automatic");
  Serial.print("\",\"scenario\":\"");
  Serial.print(actuator_firmware::kScenarios[selectedScenario].name);
  Serial.print("\",\"cycle\":"); Serial.print(currentCycle);
  Serial.print(",\"elapsed_seconds\":");
  Serial.print(currentCycle * actuator_firmware_config::kCycleIntervalSeconds, 0);
  Serial.print(",\"vibration_input\":"); Serial.print(inputs.vibration_level, 6);
  Serial.print(",\"current_a\":"); Serial.print(inputs.current_a, 6);
  Serial.print(",\"temperature_c\":"); Serial.print(inputs.temperature_c, 4);
  Serial.print(",\"predicted_fault\":\""); Serial.print(actuator_model::kFaultLabels[result.fault]);
  Serial.print("\",\"probabilities\":[");
  for (size_t i = 0; i < actuator_model::kClassCount; ++i) {
    if (i) Serial.print(',');
    Serial.print(result.probabilities[i], 6);
  }
  Serial.print("],\"fusion_score\":");
  Serial.print(features[actuator_model::FUSION_SCORE], 6);
  Serial.print(",\"health_score\":"); printNumberOrNull(result.health);
  Serial.print(",\"risk\":\""); Serial.print(result.risk);
  Serial.print("\",\"trend\":\""); Serial.print(result.trend);
  Serial.print("\",\"rul_status\":\""); Serial.print(result.rul_status);
  Serial.print("\",\"rul_cycles\":"); printNumberOrNull(result.rul_cycles, 2);
  Serial.print(",\"slope_health_per_cycle\":"); printNumberOrNull(result.slope, 6);
  Serial.print(",\"r_squared\":"); printNumberOrNull(result.r_squared, 6);
  Serial.println("}");
  ++currentCycle;
  if (currentCycle >= actuator_firmware::kScenarioCycles) autoPlayback = false;
}

void selectScenario(int scenario) {
  selectedScenario = scenario;
  currentCycle = 0;
  monitor.reset();
  previousManualTemperatureAvailable = false;
  manualBaselineAvailable = false;
  Serial.print("Selected scenario ");
  Serial.println(actuator_firmware::kScenarios[selectedScenario].name);
  emitCycle();
}

void handleCommand(char command) {
  if (command >= '0' && command <= '3') selectScenario(command - '0');
  else if (command == 'n' || command == 'N') {
    autoPlayback = false;
    emitCycle();
  } else if (command == 'a' || command == 'A') {
    autoPlayback = !autoPlayback;
    Serial.println(autoPlayback ? "Auto playback ON" : "Auto playback OFF");
  } else if (command == 'm' || command == 'M') {
    manualSensorMode = !manualSensorMode;
    autoPlayback = true;
    currentCycle = 0;
    monitor.reset();
    previousManualTemperatureAvailable = false;
    manualBaselineAvailable = false;
    Serial.println(manualSensorMode ? "MANUAL SENSOR MODE ON" : "AUTOMATIC SCENARIO MODE ON");
    emitCycle();
  } else if (command == 'c' || command == 'C') {
    if (!manualSensorMode) {
      Serial.println("Automatic simulator profiles already have a known healthy reference.");
      return;
    }
    const SensorInputs inputs = readManualSensors();
    float reference[actuator_model::kFeatureCount];
    actuator_firmware::manual_sensor_features(selectedScenario, 0, inputs.vibration_level,
        inputs.current_a, inputs.temperature_c, 0.0f, false, reference);
    for (size_t i = 0; i < actuator_model::kRawFeatureCount; ++i)
      manualHealthyBaseline[i] = reference[i];
    if (!actuator_model::append_baseline_features(reference, manualHealthyBaseline)) {
      Serial.println("Healthy reference rejected: measurements are incomplete or invalid.");
      return;
    }
    manualBaselineAvailable = true;
    currentCycle = 0;
    monitor.reset();
    previousManualTemperatureAvailable = false;
    Serial.println("Verified healthy control reference captured. Monitoring restarted.");
    emitCycle();
  } else if (command == 'r' || command == 'R') selectScenario(selectedScenario);
  else if (command == 'h' || command == 'H' || command == '?') printHelp();
}

void setup() {
  Serial.begin(115200);
  analogReadResolution(12);
  Wire.begin(21, 22);
  lcd.init();
  lcd.backlight();
  writeLcdLine(0, "EDGE-AI ACTUATOR");
  writeLcdLine(1, "INITIALIZING...");
  writeLcdLine(2, "LED SELF-TEST");
  writeLcdLine(3, "PLEASE WAIT");
  pinMode(kGreenLed, OUTPUT);
  pinMode(kYellowLed, OUTPUT);
  pinMode(kRedLed, OUTPUT);
  pinMode(kVibrationInput, INPUT);
  pinMode(kCurrentInput, INPUT);
  pinMode(kTemperatureInput, INPUT);
  delay(200);
  Serial.println("Edge-AI Robotic Actuator Monitor (illustrative Wokwi demo)");
  testRiskLeds();
  printHelp();
  selectScenario(0);
  lastPlaybackMs = millis();
}

void loop() {
  while (Serial.available()) {
    const char command = static_cast<char>(Serial.read());
    if (command != '\r' && command != '\n' && command != ' ') handleCommand(command);
  }
  const unsigned long now = millis();
  if (autoPlayback && currentCycle < actuator_firmware::kScenarioCycles &&
      now - lastPlaybackMs >= kPlaybackIntervalMs) {
    lastPlaybackMs = now;
    emitCycle();
  }
}
