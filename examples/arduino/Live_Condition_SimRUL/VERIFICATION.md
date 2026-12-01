# Verification record

Prepared 25 October 2026. No upload or physical motor test was performed.

Sensor-recovery revision v2: near-range acceleration no longer latches the sensor off; every-report device probing restores automatic recovery. Finite readings are displayed with low sample counts while baseline/risk updates wait for adequate coverage. GPIO34 input mode is restored and impossible +/-5 A sensor values are rejected. ADC diagnostics were added. These changes address identified code defects; they do not establish why the photographed current signal was invalid.

- Target build passed: Arduino CLI, FQBN `esp32:esp32:esp32`, ESP32 core 3.3.12.
- Program storage: 335,840 bytes of 1,310,720 (25%).
- Static/global RAM: 23,996 bytes of 327,680 (7%). These figures are compiler reports, not measured peak runtime memory or latency.
- Installed libraries used: Adafruit ADXL345 1.3.4, Adafruit Unified Sensor 1.1.15, Adafruit BusIO 1.17.4, DallasTemperature 4.0.6, OneWire 2.3.8, hd44780 1.3.2; core Wire/Preferences.
- Portable C++ logic checks passed: WAIT/fault exposure freeze, baseline LOW-risk consumption, HIGH-risk multiplier, recovery without damage repair, asymmetric risk thresholds, invalid severity handling and virtual-life exhaustion.
- Host tests do not exercise I2C/ADC faults, LCD electrical compatibility, actual timing, NVS persistence on the board, or actuator behavior. Verify these physically before presenting measured results.

To repeat the host checks from this folder on macOS:

```sh
clang++ -std=c++11 -Wall -Wextra -pedantic -I . tests/logic_checks.cpp -o /tmp/live_simrul_checks
/tmp/live_simrul_checks
```

This is an illustrative exposure simulator paired with live condition monitoring. Passing these checks is not evidence of physical remaining-life accuracy or a trained lifetime model.
