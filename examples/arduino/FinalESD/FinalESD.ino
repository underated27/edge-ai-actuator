#include <Arduino.h>
#include <Wire.h>
#include <Adafruit_Sensor.h>
#include <Adafruit_ADXL345_U.h>
#include <OneWire.h>
#include <DallasTemperature.h>
#include <hd44780.h>
#include <hd44780ioClass/hd44780_I2Cexp.h>
#include <math.h>
#include <string.h>

// ---------- Pins ----------
const int CURRENT_PIN = 34;
const int TEMP_PIN = 4;

const int GREEN_LED = 27;
const int YELLOW_LED = 26;
const int RED_LED = 25;

const int PWMA = 14;
const int AIN1 = 16;
const int AIN2 = 17;
const int STBY = 13;

// ACS712-5A with TWO equal 10k divider resistors.
const float CURRENT_SENSITIVITY = 0.0925f;

// ---------- Devices ----------
hd44780_I2Cexp lcd;
Adafruit_ADXL345_Unified accel(12345);

OneWire oneWire(TEMP_PIN);
DallasTemperature temperatureSensor(&oneWire);

// ---------- Status ----------
bool lcdOK = false;
bool accelOK = false;
bool tempOK = false;
bool calibrationOK = false;
bool currentOK = false;
bool motorRunning = false;

float temperatureC = NAN;
float currentA = NAN;
float vibrationRMS = NAN;
float zeroVolts = 1.25f;
float adcVolts = NAN;

float gx = 0, gy = 0, gz = 0;
bool gravityReady = false;

double voltageSum = 0;
double vibrationSum = 0;
uint32_t currentSamples = 0;
uint32_t vibrationSamples = 0;
bool adcFault = false;

uint32_t motorStarts = 0;
uint32_t sampleAt = 0;
uint32_t reportAt = 0;
uint32_t temperatureAt = 0;

// ---------- Display ----------
void lcdLine(uint8_t row, const char *message)
{
  if (!lcdOK) return;

  char padded[17];
  snprintf(padded, sizeof(padded), "%-16.16s", message);

  lcd.setCursor(0, row);
  lcd.print(padded);
}

const char *motorState()
{
  return motorRunning ? "RUN" : "STOP";
}

void displayReadings()
{
  char line[40];
  char t[12], i[12], v[12];

  if (tempOK)
    snprintf(t, sizeof(t), "%.1f", temperatureC);
  else
    strcpy(t, "NA");

  if (currentOK)
    snprintf(i, sizeof(i), "%.3f", currentA);
  else
    strcpy(i, "NA");

  if (isfinite(vibrationRMS))
    snprintf(v, sizeof(v), "%.2f", vibrationRMS);
  else
    strcpy(v, "NA");

  if ((millis() / 4000) % 2 == 0)
  {
    snprintf(line, sizeof(line), "T:%s I:%s", t, i);
    lcdLine(0, line);

    snprintf(line, sizeof(line), "V:%s %s", v, motorState());
    lcdLine(1, line);
  }
  else
  {
    snprintf(line, sizeof(line), "A:%s T:%s I:%s",
             accelOK ? "OK" : "NA",
             tempOK ? "OK" : "NA",
             currentOK ? "OK" : "NA");
    lcdLine(0, line);

    snprintf(line, sizeof(line), "%s Starts:%lu",
             motorState(), (unsigned long)motorStarts);
    lcdLine(1, line);
  }
}

// ---------- Motor ----------
void stopMotor()
{
  digitalWrite(PWMA, LOW);
  digitalWrite(STBY, LOW);
  digitalWrite(AIN1, LOW);
  digitalWrite(AIN2, LOW);

  motorRunning = false;
}

void resetSamples()
{
  voltageSum = 0;
  vibrationSum = 0;
  currentSamples = 0;
  vibrationSamples = 0;
  adcFault = false;
}

void startMotor()
{
  if (motorRunning) return;

  if (!currentOK)
  {
    Serial.println("# Start blocked: check ACS712 and send z.");
    return;
  }

  digitalWrite(PWMA, LOW);
  digitalWrite(AIN1, HIGH);
  digitalWrite(AIN2, LOW);
  digitalWrite(STBY, HIGH);
  digitalWrite(PWMA, HIGH);

  motorRunning = true;
  motorStarts++;

  resetSamples();
  reportAt = millis();

  Serial.println("# Motor running continuously forward.");
}

// ---------- LEDs ----------
void testLEDs()
{
  const int pins[] = {GREEN_LED, YELLOW_LED, RED_LED};

  for (int pin : pins)
    digitalWrite(pin, LOW);

  for (int pin : pins)
  {
    digitalWrite(pin, HIGH);
    delay(400);
    digitalWrite(pin, LOW);
  }
}

// ---------- Current calibration ----------
void calibrateCurrent()
{
  stopMotor();

  lcdLine(0, "ACS712 ZERO");
  lcdLine(1, "Motor stopped");
  delay(500);

  double sum = 0;
  bool plausible = true;

  for (int n = 0; n < 200; n++)
  {
    uint32_t mv = analogReadMilliVolts(CURRENT_PIN);

    if (mv < 900 || mv > 1600)
      plausible = false;

    sum += mv / 1000.0;
    delay(5);
  }

  zeroVolts = sum / 200.0;
  calibrationOK = plausible;
  currentOK = plausible;

  Serial.print("# Zero voltage at GPIO34: ");
  Serial.print(zeroVolts, 4);
  Serial.println(" V");

  if (!calibrationOK)
    Serial.println("# Check ACS712 5V, GND and resistor divider.");

  resetSamples();
  sampleAt = reportAt = millis();
}

// ---------- Temperature ----------
void updateTemperature()
{
  if (millis() - temperatureAt < 1000) return;

  float value = temperatureSensor.getTempCByIndex(0);

  tempOK = isfinite(value) &&
           value != DEVICE_DISCONNECTED_C &&
           value >= -55 && value <= 125;

  temperatureC = tempOK ? value : NAN;

  temperatureSensor.requestTemperatures();
  temperatureAt = millis();
}

// ---------- Vibration and current ----------
bool accelerometerPresent()
{
  Wire.beginTransmission(0x53);
  Wire.write(0x00);

  if (Wire.endTransmission(false) != 0)
    return false;

  if (Wire.requestFrom((uint8_t)0x53, (uint8_t)1) != 1)
    return false;

  return Wire.read() == 0xE5;
}

void sampleInputs()
{
  uint32_t now = millis();

  if (now - sampleAt < 10) return;
  sampleAt = now;

  uint32_t mv = analogReadMilliVolts(CURRENT_PIN);

  if (mv < 100 || mv > 2400)
    adcFault = true;

  voltageSum += mv / 1000.0;
  currentSamples++;

  if (!accelOK) return;

  sensors_event_t event;
  accel.getEvent(&event);

  float x = event.acceleration.x;
  float y = event.acceleration.y;
  float z = event.acceleration.z;

  if (!isfinite(x) || !isfinite(y) || !isfinite(z))
    return;

  if (!gravityReady)
  {
    gx = x;
    gy = y;
    gz = z;
    gravityReady = true;
  }

  gx += 0.02f * (x - gx);
  gy += 0.02f * (y - gy);
  gz += 0.02f * (z - gz);

  float dx = x - gx;
  float dy = y - gy;
  float dz = z - gz;

  vibrationSum += dx * dx + dy * dy + dz * dz;
  vibrationSamples++;
}

// ---------- Reporting ----------
void printValue(float value, int decimals)
{
  if (isfinite(value))
    Serial.print(value, decimals);
  else
    Serial.print("NA");
}

void report()
{
  accelOK = accelerometerPresent();

  adcVolts = currentSamples > 0
                 ? voltageSum / currentSamples : NAN;

  currentOK = calibrationOK &&
              currentSamples > 0 &&
              !adcFault;

  currentA = currentOK
                 ? (adcVolts - zeroVolts) / CURRENT_SENSITIVITY
                 : NAN;

  vibrationRMS = accelOK && vibrationSamples > 0
                     ? sqrt(vibrationSum / vibrationSamples)
                     : NAN;

  Serial.print("Temperature=");
  printValue(temperatureC, 2);
  Serial.print(" C | Current=");
  printValue(currentA, 3);
  Serial.print(" A | Vibration=");
  printValue(vibrationRMS, 3);
  Serial.print(" m/s2 | ADC=");
  printValue(adcVolts, 4);
  Serial.print(" V | Motor=");
  Serial.print(motorState());
  Serial.print(" | Starts=");
  Serial.println(motorStarts);

  digitalWrite(GREEN_LED, accelOK && tempOK && currentOK);
  digitalWrite(YELLOW_LED, currentOK && (!accelOK || !tempOK));
  digitalWrite(RED_LED, !currentOK);

  displayReadings();
  resetSamples();
}

// ---------- Serial commands ----------
void commands()
{
  while (Serial.available())
  {
    char command = Serial.read();

    if (command == 's' || command == 'S')
    {
      startMotor();
    }
    else if (command == 'p' || command == 'P')
    {
      stopMotor();
      Serial.println("# Motor stopped. Send s to restart.");
    }
    else if (command == 'z' || command == 'Z')
    {
      if (!motorRunning)
        calibrateCurrent();
      else
        Serial.println("# Send p before calibration.");
    }
    else if (command == 'l' || command == 'L')
    {
      if (!motorRunning)
        testLEDs();
      else
        Serial.println("# Send p before LED test.");
    }
  }
}

// ---------- Setup ----------
void setup()
{
  pinMode(PWMA, OUTPUT);
  pinMode(AIN1, OUTPUT);
  pinMode(AIN2, OUTPUT);
  pinMode(STBY, OUTPUT);
  stopMotor();

  pinMode(GREEN_LED, OUTPUT);
  pinMode(YELLOW_LED, OUTPUT);
  pinMode(RED_LED, OUTPUT);

  pinMode(CURRENT_PIN, INPUT);
  analogReadResolution(12);
  analogSetPinAttenuation(CURRENT_PIN, ADC_11db);

  Serial.begin(115200);

  Wire.begin(21, 22);
  Wire.setClock(100000);
  Wire.setTimeOut(50);
  delay(500);

  int lcdStatus = lcd.begin(16, 2);
  lcdOK = (lcdStatus == 0);

  Serial.print("# LCD initialization status: ");
  Serial.println(lcdStatus);

  if (lcdOK)
  {
    lcd.backlight();
    lcdLine(0, "COMPONENT TEST");
    lcdLine(1, "Starting...");
  }

  testLEDs();

  accelOK = accel.begin(0x53);

  if (accelOK)
  {
    accel.setRange(ADXL345_RANGE_4_G);
    accel.setDataRate(ADXL345_DATARATE_100_HZ);
  }

  calibrateCurrent();

  lcdLine(0, "Motor starts");
  lcdLine(1, "in 2 seconds");
  delay(2000);

  temperatureSensor.begin();
  temperatureSensor.setResolution(12);
  temperatureSensor.setWaitForConversion(false);
  temperatureSensor.requestTemperatures();
  temperatureAt = millis();

  Serial.println("# p = stop motor");
  Serial.println("# s = start continuous running");
  Serial.println("# z = calibrate current while stopped");
  Serial.println("# l = LED test while stopped");

  sampleAt = reportAt = millis();

  startMotor();
}

void loop()
{
  commands();
  updateTemperature();
  sampleInputs();

  if (millis() - reportAt >= 1000)
  {
    reportAt = millis();
    report();
  }
}