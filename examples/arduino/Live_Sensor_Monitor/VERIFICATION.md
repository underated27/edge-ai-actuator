# Verification

Compiled successfully with the locally installed ESP32 core 3.3.12 for esp32:esp32:esp32 (ESP32 Dev Module).

- Program storage: 326608 of 1310720 bytes (24%).
- Global variables: 23940 of 327680 bytes (7%).
- Installed libraries: Adafruit ADXL345 1.3.4, Adafruit Unified Sensor 1.1.15, Adafruit BusIO 1.17.4, OneWire 2.3.8, DallasTemperature 4.0.6, hd44780 1.3.2.

Host C++ checks compiled the actual severity and assessment functions extracted from this sketch. Checks passed for a signed -0.8 A normal reference, equivalent positive current, medium/high current, vibration-induced high risk, recovery, missing sensors, insufficient sampling, stopped motor, reference capture/missing reference, and high temperature. Static checks confirm there is no saved simulated damage or nominal-lifetime countdown and both outputs explicitly mark RUL unavailable.

The sketch has not been uploaded or tested on the physical hardware by the assistant. ADC/current accuracy, sensor mounting, motor suitability, LCD visibility, and operating limits require the user's bench checks. A successful compile and logic checks do not validate a prognostic model.
