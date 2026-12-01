#pragma once

namespace actuator_hardware {
// The user specified a 20x2 module. Set to 16 for a 16x2 module.
#ifndef ACTUATOR_LCD_COLUMNS
#define ACTUATOR_LCD_COLUMNS 20
#endif
static constexpr int kLcdColumns = ACTUATOR_LCD_COLUMNS;
static_assert(kLcdColumns == 16 || kLcdColumns == 20, "Use a 16x2 or 20x2 LCD");
static constexpr int kSdaPin = 21;
static constexpr int kSclPin = 22;
static constexpr int kCurrentPin = 34;
static constexpr int kTemperaturePin = 4;
static constexpr int kGreenLed = 27;
static constexpr int kYellowLed = 26;
static constexpr int kRedLed = 25;
// ACS712-5A: 0.185 V/A before the two equal 10k divider resistors.
static constexpr float kAdcVoltsPerAmp = 0.0925f;
// A one-minute observation interval preserves the original trend time scale.
static constexpr unsigned long kTrendIntervalMs = 60000;
}  // namespace actuator_hardware
