# Live condition monitoring with simulated RUL

## Sensor-recovery fix v2

This revision fixes a regression: one accelerometer sample above the near-range-limit check previously set `accelOK=false` permanently. Clipping and invalid samples now invalidate only their current measurement window; the device ID is checked on every report and sampling can recover automatically. Low sample coverage no longer hides otherwise finite readings or by itself triggers a sensor FAULT; it remains a WAIT condition for baseline capture and risk/RUL updates. Explicit `pinMode(GPIO34, INPUT)` from the working component-test sketch is restored.

The ACS712 conversion formula is unchanged. Its reported current must also lie within the nominal +/-5 A measurement range; invalid results show NA instead of being used to compute risk. Such rejection identifies unreliable data, not its electrical cause. New CSV columns show ADC average, zero reference, sample counts, minimum/maximum millivolts and accelerometer clipping. Comment-prefixed `# CHECK` lines identify missing inputs and sampling problems. Capture these lines if a problem remains. Do not change wiring simply because the previous firmware displayed FAULT.

This firmware is a demonstration of live sensor acquisition and an **assumed exposure model**. It contains no trained fault classifier or trained lifetime regressor, does not ingest the KUKA dataset, and does not validate real BO-motor life. `Cond` is an instantaneous condition index, NOT a measured percentage of remaining physical life.

## Open and upload

Keep `Live_Condition_SimRUL.ino` and `demo_logic.h` together in the `Live_Condition_SimRUL` folder. Open the `.ino` in Arduino IDE. Select your classic ESP32 DevKit V1 / ESP32 Dev Module, select its port, and upload. Serial Monitor: **115200 baud**.

Libraries: Adafruit ADXL345, Adafruit Unified Sensor (and Adafruit BusIO dependency), OneWire, DallasTemperature, hd44780 by Bill Perry. Preferences and Wire are provided by the ESP32 core.

| Item | Connection |
|---|---|
| ADXL345 SDA / SCL | GPIO21 / GPIO22, 3.3 V; CS to 3.3 V, SDO to GND |
| LCD SDA / SCL | GPIO21 / GPIO22 via BSS138 level shifter; LCD VCC 5 V |
| Level shifter LV / HV | ESP32 3V3 / regulated 5 V |
| DS18B20 DATA | GPIO4, with 4.7 kΩ pull-up to 3.3 V; sensor VDD 3.3 V |
| ACS712-5A OUT | OUT -> 10 kΩ -> GPIO34; GPIO34 -> separate 10 kΩ -> GND |
| ACS712 VCC / GND | Regulated 5 V / common GND |
| Current path | Regulated motor 5 V -> IP+; IP− -> TB6612 VM |
| Driver logic VCC | ESP32 3V3 |
| PWMA / AIN1 / AIN2 / STBY | GPIO14 / GPIO16 / GPIO17 / GPIO13 |
| Green / yellow / red LED | GPIO27 / GPIO26 / GPIO25; each has its own 330 Ω series resistor |
| Motor | Driver AO1 / AO2; 100 nF across motor terminals |

USB powers the ESP32. Battery through a motor-rated 5 V regulator powers the motor, ACS712 and LCD. Connect all grounds together. While USB powers the ESP32, do not connect external positive power to ESP32 VIN/5V/3V3. Driver unused BIN1/BIN2/PWMB go to GND; BO1/BO2 remain unconnected.

## First demonstration

1. Power the regulated battery circuit before resetting the USB-connected ESP32. Current calibration requires the ACS712 to be powered and the motor stopped.
2. The motor starts continuously forward after zero calibration and a two-second delay. It starts again on MCU reset.
3. Keep the motor firmly mounted and operating normally, with no deliberate disturbance. After two seconds of settling, the firmware averages eight one-second vibration windows as its normal baseline. This is an operator-verified reference, not an automated proof of health.
4. Once the baseline completes, condition, LOW/MED/HIGH risk and LEDs update once per second. Apply a gentle disturbance to the stationary mounting base, keeping hands and loose items away from the rotating shaft. Do not move wires or the sensor mounting during the comparison.
5. Return the base to normal. Risk and condition should recover after smoothing; accumulated simulated damage must not decrease.
6. Send `p` to stop. Save the Serial Monitor CSV output, including the configuration/comment lines. Disconnect/reconnect power only after stopping the motor.

The motor is not automatically stopped by HIGH risk, a sensor fault, or exhausted simulated life. This is not a protection controller. An ACS712 plausibility check cannot reliably detect every disconnected analog input or establish current accuracy. Check current against a meter before quantitative experiments.

## Keys

| Key | Action |
|---|---|
| `p` | Stop motor, freeze and save simulated damage |
| `s` | Start continuous forward running |
| `c` | Recapture operator-verified normal vibration baseline; does not reset damage |
| `z` | Recalibrate current zero, only while stopped |
| `r` | Reset virtual damage to zero, only while stopped; starts a new simulation scenario |
| `i` | Reinitialize missing sensors while stopped; then send `s` to capture a baseline |

## Risk and simulation assumptions

- ADXL345 sampling is approximately 100 Hz. Dynamic acceleration RMS removes a slowly tracked gravity component. This is unsuitable for claims about high-frequency bearing signatures; rotation/handling also affects it.
- Vibration warning = max(1.8 × baseline, baseline + 0.15 m/s²). High = max(3 × baseline, baseline + 0.50 m/s²).
- Illustrative current warning/high = 0.35/0.65 A; temperature warning/high = 45/60 °C. These are configurable demonstration anchors, not manufacturer failure limits. Adjust for your motor; high current or temperature can keep the risk elevated even when vibration settles.
- The maximum normalized sensor severity is smoothed, with distinct entry/exit boundaries for risk states. LOW is green, MED yellow, HIGH red. WAIT is yellow; sensor FAULT blinks yellow and shows unavailable output.
- Simulated nominal life is **120 minutes**. Damage rate multipliers: LOW 1×, MED 5×, HIGH 15×. These values are assumptions selected for demonstration, not measurements fitted from wear tests.
- `damage += elapsed_seconds × multiplier / (120 × 60)`, capped at 1. `SIM-RUL = (1 − damage) × 120 minutes`, assuming future LOW-risk operation. It does not jump upward when stress settles. Sustained high risk consumes the virtual budget faster.
- WAIT, missing inputs, sampling gaps over 1.5 s, startup, baseline capture and motor stop do not count as known simulated exposure. The simulation integrates the previous valid risk interval. It does not account for unobserved real damage.
- Damage is saved in ESP32 NVS every 60 seconds and on `p` or `r`. It survives ordinary resets if NVS works; an abrupt power loss can lose up to roughly 60 seconds of unsaved virtual exposure. Erasing flash also clears it. Baseline is deliberately recaptured at boot. Failed storage is reported over serial.
- `Cond` can recover because it describes recent operating condition. Simulated damage cannot recover without explicit scenario reset.

## Evidence to collect

Record steady operation, disturbance, recovery and pause as separate timestamped trial segments. Repeat with unchanged mounting/load. Capture synchronized LCD/LED video and Serial CSV. Report response time, flicker, missing-sensor behavior and ESP32 inference/update cost separately from simulation assumptions. Do not claim RUL accuracy from this demonstration. A later trained RUL model needs separate lifetime trajectories, independent test assets and prediction-error evaluation.

## Verification

See the delivered verification note for the compile result and host logic checks. Compilation does not validate wiring, sensor accuracy, timing on the physical board, or real motor lifetime.
