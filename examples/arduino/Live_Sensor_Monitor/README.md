# Live sensor monitor

This version reads the real ADXL345, ACS712-5A, and DS18B20, prints live temperature, current, vibration RMS, and latest acceleration X/Y/Z in Serial Monitor every second. The LCD is reserved for health, risk, and RUL availability. There are no generated measurements, simulated damage, lifetime countdown, or saved simulation state.

RUL is always **NA (no model)**. No validated lifetime model or failure endpoint is available for this motor. Health is an illustrative condition index from current/vibration deviations and temperature, not measured wear, life remaining, a learned classifier, or a percentage probability of failure.

## Upload and check

1. Open `Live_Sensor_Monitor.ino` in Arduino IDE. Select the existing ESP32 Dev Module board and the connected serial port.
2. Use the already-installed Adafruit ADXL345, Adafruit Unified Sensor, OneWire, DallasTemperature, and hd44780 libraries.
3. Verify, then upload. The motor starts automatically after stopped-current calibration and a two-second warning if the ADC zero is plausible. It runs continuously until `p`.
4. Open Serial Monitor at 115200 baud. Opening it may reset the board and repeat startup.
5. Send `p`; confirm stopped current is near zero. Send `z` only if zero calibration needs repeating, with no motor current flowing. Plausibility does not verify sensor accuracy: check against a meter before treating values as accurate.
6. Send `s`. Verify the motor is operating normally at its intended load and voltage, with stable sensor mounting. Send `c` and keep it steady for eight valid one-second reference windows. Capture uses both vibration and current magnitude. Missing samples restart capture; stopped capture is cancelled.
7. Observe sensor inputs in Serial Monitor at 115200 baud. The LCD first row shows Health out of 100; the second row shows R (risk) and RUL:NA. During reference capture or stopped/waiting operation, the first row gives the relevant status. No sensor-input page rotates onto the LCD. All outputs also appear in Serial Monitor.
8. Send `p` to stop. No simulation reset command is needed. Sensor faults do not automatically stop the motor.

## LEDs and controls

Green GPIO27 means LOW risk; yellow GPIO26 means MEDIUM risk or WAIT; red GPIO25 means HIGH risk. Yellow blinks for missing/invalid sensor data. Before reference capture, during capture/settling, or with the motor stopped, Health is NA and risk is WAIT if sensors are valid. A sensor fault makes the combined health unavailable while other valid sensor readings remain visible.

`p`: stop. `s`: start continuously. `c`: capture a verified-normal running reference. `z`: stopped-current zero calibration (clears reference). `l`: LED test while stopped. `i`: reinitialize sensors while stopped (clears reference). Uppercase commands work too. A reference lasts until reset/recalibration/reinitialization or another `c`; a changed load, mounting, or supply requires reassessment before a new reference.

## Assessment limitations

Temperature severity rises from zero at 35 C to warning at 45 C and high at 60 C. Vibration warning is max(1.8 times reference, reference + 0.15 m/s2); high is max(3 times reference, reference + 0.50 m/s2). Current-magnitude warning is max(1.5 times reference, reference + 0.15 A); high is max(2 times reference, reference + 0.35 A). These are illustrative demonstration settings, not manufacturer limits. The largest severity controls the score; smoothing and hysteresis stabilize the display. Settled HIGH requires the smoothed severity to reach 0.95.

Health = round(100 * (1 - smoothed severity)). It can recover when a disturbance ends because it describes current measured conditions. It is not accumulated wear. Establishing a reference at a defective or overloaded condition can hide that condition; reference capture is not a safety check. Use a verified normal motor/reference and independent rated-current/temperature limits for any protection application. No protection trip is implemented here.

ADXL345 data is sampled at roughly 100 Hz and gravity is removed with a moving low-pass estimate. Reported vibration is dynamic vector RMS in m/s2 for this acquisition method. It is not a calibrated industrial vibration severity measurement. Near-clipped windows are rejected and recover automatically. ACS712 current is signed mean supply current over each window, not current RMS; risk uses its magnitude. Sensor absence cannot always be detected by a plausible analog voltage alone.

## Existing wiring

- ADXL345/LCD I2C: SDA21, SCL22; preserve the existing LCD level shifter and 5V supply.
- DS18B20: data GPIO4 with existing 4.7k pull-up to 3.3V.
- ACS712-5A: VCC5V; OUT through 10k to GPIO34, second 10k GPIO34 to GND. Code uses 0.0925 V/A at the divided ADC input.
- LEDs: green27, yellow26, red25 through existing current-limiting resistors to LED anodes, cathodes GND.
- TB6612FNG: PWMA14, AIN116, AIN217, STBY13; logic VCC3.3V, motor VM regulated5V, common GND.
- USB powers ESP32; the regulated battery supply powers motor/LCD/current sensor. Do not connect external positive supply to ESP32 VIN/5V/3V3 while USB powers it. Preserve common grounds.

The old simulation sketch is left as a separate project; this sketch does not read or modify its saved simulated damage.
