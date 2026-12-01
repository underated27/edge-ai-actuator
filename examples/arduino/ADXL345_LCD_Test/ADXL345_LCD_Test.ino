/*
  Classic ESP32 + ADXL345 + 16x2 PCF8574T LCD functional test.
  Library: LiquidCrystal I2C by Frank de Brabander (lcd.init API).

  LCD bus: SDA GPIO21, SCL GPIO22. PCF8574T address auto-detected.
  ADXL345 bus: SDA GPIO32, SCL GPIO14; supply and pull-ups at 3.3V.
  ADXL345 CS -> 3V3, SDO -> GND, GND -> common GND.
  INT1 and INT2 are unused. Breakout must support a 3.3V supply.

  These are SEPARATE buses: do not join their SDA or SCL lines.
  Separate buses isolate the ADXL345 from the LCD signal voltage.
  They do not resolve the previously discussed LCD-to-ESP32 voltage
  compatibility concern when a 5V backpack is connected directly.

  Output is acceleration in g, not vibration RMS or a fault diagnosis.
  Motor controls and LEDs are held LOW during this test.
*/

#include <Arduino.h>
#include <Wire.h>
#include <LiquidCrystal_I2C.h>

TwoWire accelBus(1);
LiquidCrystal_I2C *lcd = nullptr;
uint8_t accelAddress = 0;

void lcdLine(uint8_t row, const char *message)
{
  if (lcd == nullptr) return;
  char padded[17];
  snprintf(padded, sizeof(padded), "%-16.16s", message);
  lcd->setCursor(0, row);
  lcd->print(padded);
}

void stopWithError(const char *first, const char *second)
{
  Serial.println(first);
  Serial.println(second);
  lcdLine(0, first);
  lcdLine(1, second);
  while (true) delay(1000);
}

bool readRegisters(uint8_t address, uint8_t reg,
                   uint8_t *data, uint8_t count)
{
  accelBus.beginTransmission(address);
  accelBus.write(reg);
  if (accelBus.endTransmission(false) != 0) return false;

  if (accelBus.requestFrom(address, size_t(count)) != count)
    return false;

  for (uint8_t i = 0; i < count; i++)
    data[i] = accelBus.read();

  return true;
}

bool writeRegister(uint8_t reg, uint8_t value)
{
  accelBus.beginTransmission(accelAddress);
  accelBus.write(reg);
  accelBus.write(value);
  return accelBus.endTransmission() == 0;
}

int16_t signedAxis(uint8_t low, uint8_t high)
{
  return int16_t(uint16_t(low) | (uint16_t(high) << 8));
}

void setup()
{
  Serial.begin(115200);

  // Keep the actuator stopped even if the full project is wired.
  const uint8_t outputs[] = {13, 18, 19, 23, 25, 26, 27};
  for (uint8_t pin : outputs)
  {
    pinMode(pin, OUTPUT);
    digitalWrite(pin, LOW);
  }

  if (!Wire.begin(21, 22, 100000))
    stopWithError("LCD BUS ERROR", "Check GPIO21/22");

  // PCF8574T uses addresses 0x20 through 0x27.
  uint8_t lcdAddress = 0;
  for (uint8_t address = 0x20; address <= 0x27; address++)
  {
    Wire.beginTransmission(address);
    if (Wire.endTransmission() == 0)
    {
      lcdAddress = address;
      break;
    }
  }

  if (lcdAddress == 0)
    stopWithError("LCD NOT FOUND", "Check LCD wiring");

  static LiquidCrystal_I2C display(lcdAddress, 16, 2);
  lcd = &display;
  lcd->init();
  lcd->backlight();
  lcd->clear();
  Serial.printf("LCD address: 0x%02X\n", lcdAddress);
  lcdLine(0, "ADXL345 TEST");
  lcdLine(1, "Checking ID...");

  if (!accelBus.begin(32, 14, 100000))
    stopWithError("ACCEL BUS ERROR", "Check GPIO32/14");

  delay(100);
  const uint8_t candidates[] = {0x53, 0x1D};
  for (uint8_t address : candidates)
  {
    uint8_t id = 0;
    bool replied = readRegisters(address, 0x00, &id, 1);
    Serial.printf("ADXL candidate 0x%02X: reply=%d ID=0x%02X\n",
                  address, replied, id);
    if (replied && id == 0xE5)
    {
      accelAddress = address;
      break;
    }
  }

  if (accelAddress == 0)
    stopWithError("ADXL NOT FOUND", "Check wiring/CS");

  // Standby, full-resolution +/-2g, 100Hz, no interrupts, FIFO bypass.
  bool configured = writeRegister(0x2D, 0x00) &&
                    writeRegister(0x31, 0x08) &&
                    writeRegister(0x2C, 0x0A) &&
                    writeRegister(0x2E, 0x00) &&
                    writeRegister(0x38, 0x00) &&
                    writeRegister(0x2D, 0x08);

  uint8_t format = 0;
  uint8_t power = 0;
  if (!configured ||
      !readRegisters(accelAddress, 0x31, &format, 1) ||
      !readRegisters(accelAddress, 0x2D, &power, 1) ||
      format != 0x08 || power != 0x08)
    stopWithError("ADXL INIT ERROR", "Check 3V3 / bus");

  Serial.printf("ADXL345 found at 0x%02X, ID 0xE5\n", accelAddress);
  lcdLine(0, "ADXL345 FOUND");
  lcdLine(1, "Tilt to test");
  delay(1000);
}

void loop()
{
  uint8_t data[6];
  if (!readRegisters(accelAddress, 0x32, data, sizeof(data)))
  {
    lcdLine(0, "I2C READ ERROR");
    lcdLine(1, "Check GPIO32/14");
    Serial.println("ADXL345 read failed");
    delay(500);
    return;
  }

  float x = signedAxis(data[0], data[1]) * 0.0039f;
  float y = signedAxis(data[2], data[3]) * 0.0039f;
  float z = signedAxis(data[4], data[5]) * 0.0039f;

  char line[32];
  snprintf(line, sizeof(line), "X:%+5.2f Y:%+5.2f", x, y);
  lcdLine(0, line);
  snprintf(line, sizeof(line), "Z:%+5.2f g", z);
  lcdLine(1, line);
  Serial.printf("X=%+.3f g  Y=%+.3f g  Z=%+.3f g\n", x, y, z);
  delay(250);
}
