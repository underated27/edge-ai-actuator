# Live ESP32 sensor monitor

The default PlatformIO target (`esp32dev`) reads the physical ADXL345, ACS712-5A
and DS18B20. It displays H (condition health), R (risk) and RUL status on two LCD
rows. It runs continuously rather than stopping after 100 demonstration cycles.
The original synthetic model replay remains available as `esp32demo`.

## LCD size

The default is the **20×2** module specified by the user. Its first row spells out
Health and Risk. For a **16×2** module, change
`#define ACTUATOR_LCD_COLUMNS 20` to `16` in `embedded/hardware_config.h`.
The narrower version uses H and R; the second row is the same on either size.
The hd44780 library discovers the LCD backpack address/pin mapping automatically.

Example after a normal running reference:

```text
Health:100% Risk:LOW
RUL:NEED HISTORY
```

An example with a sufficiently consistent declining health history:

```text
Health:65% Risk:MED
RUL~12.3 min
```

Those numbers illustrate the layout. Actual values depend on measured inputs.
The `~` explicitly marks a trend projection. When a sensor is invalid:

```text
Health:NA Risk:FAULT
RUL:SENSOR FAULT
```

Each update pads both rows to the configured width so previous messages are erased.
Health is rounded for the 20-column display; risk uses the underlying unrounded
condition index. The Serial Monitor includes the measurements and status.

## Confirmed wiring

| Component | ESP32 connection |
|---|---|
| ADXL345 | SDA21, SCL22, I²C address 0x53, powered at 3.3 V |
| LCD | SDA21/SCL22 through the existing 3.3 V ↔ 5 V level shifter |
| Level shifter | LV3.3 V, HV5 V, common ground |
| ACS712-5A | OUT → 10k → GPIO34; separate 10k from GPIO34 to ground; sensor supply 5 V |
| DS18B20 | DATA4, existing 4.7k pull-up to 3.3 V |
| TB6612FNG | PWMA14, AIN1=16, AIN2=17, STBY13; motor AO1/AO2 |
| Risk LEDs | Green27, yellow26, red25, with existing series resistors |

The current conversion retains the working rig's **0.0925 V/A at GPIO34**, after
the two equal divider resistors. Zero is measured with the motor stopped. It is
not inferred from a running-current reading. Retain the existing power wiring and
level shifter. A plausible ADC voltage alone cannot prove current-sensor accuracy
or reliably detect every disconnected analog input.

## Upload and use

For the step-by-step Arduino IDE instructions and first-run LCD checks, see
[FLASHING_GUIDE.md](FLASHING_GUIDE.md).

PlatformIO, from this project directory:

```sh
pio run -e esp32dev
pio run -e esp32dev -t upload
pio device monitor -b 115200
```

An Arduino IDE copy is provided in
`../../examples/arduino/Edge_AI_Actuator_Live/Edge_AI_Actuator_Live.ino`.
Keep all headers beside that sketch. Select ESP32 Dev Module and the board's port.
Libraries: Adafruit ADXL345, Adafruit Unified Sensor, Adafruit BusIO, OneWire,
DallasTemperature and hd44780. When using the Arduino copy, change its adjacent
`hardware_config.h` if selecting 20 columns.

1. Power the sensors and reset the ESP32. The motor remains **stopped** at boot
   while current zero is calibrated. Check the serial LCD/calibration status.
2. Open Serial Monitor at **115200 baud**. Send `s` to start the motor.
3. Verify normal, steady motor operation at the intended load. Send `c` to capture
   eight consecutive usable one-second reference windows. Three seconds of settling
   are required after motor start. Invalid windows restart reference capture.
4. H/R update about once per second. Live temperature, signed mean current,
   vibration RMS, acceleration XYZ and diagnostic status appear in Serial Monitor.
5. RUL initially says `NEED HISTORY`. It needs five one-minute observations,
   approximately four minutes after the first eligible observation. Up to fifteen
   observations are retained. Stable operation normally produces `FLAT TREND`.
6. Send `p` to stop. Stopping, missing inputs, insufficient sample coverage,
   recalibration or new reference capture clears trend history.

| Command | Function |
|---|---|
| `s` | Start the motor continuously |
| `p` | Stop motor and clear trend history |
| `c` | Capture a verified normal running reference |
| `z` | Recalibrate current zero while stopped; clear reference/history |
| `i` | Reinitialize sensors while stopped; clear reference/history |
| `l` | Test LEDs while stopped |
| `j` / `q` | Enable / disable measured-window JSON for the dataset recorder |

The motor is not automatically stopped by HIGH risk or a sensor fault.
No board is flashed simply by building this project.

For machine-readable recording and the separate 5 V / 90–400 RPM (max 500 RPM)
dataset, see [motor5v/README.md](../../motor5v/README.md). JSON carries measured inputs
and quality/sample flags; it does not infer training labels from health/risk/RUL.

## Meaning of H, R and RUL

The ADXL345 is configured at 100 Hz. Roughly 100 readings per second produce
dynamic vector acceleration RMS in m/s² after removal of a slowly estimated gravity
vector. Near-clipped acceleration windows are rejected. ACS712 readings produce
signed mean current in amperes; condition assessment uses its magnitude. DS18B20
temperature is read asynchronously, approximately once per second.

This acquisition does **not** match the synthetic forest's 1 kHz vibration/FFT
feature contract. The physical path therefore does not send synthetic or invented
frequency features into that classifier. Its H is an illustrative measured
condition index using the existing physical rig's reference-based rules:

- Vibration warning: max(1.8 × reference, reference + 0.15 m/s²).
- Vibration severe: max(3 × reference, reference + 0.50 m/s²).
- Current warning: max(1.5 × reference magnitude, reference + 0.15 A).
- Current severe: max(2 × reference magnitude, reference + 0.35 A).
- Temperature normal/warning/severe: 35/45/60°C.

Each severity is zero at normal, 0.4 at warning and 1 at severe. The largest is
smoothed (0.55 previous + 0.45 new), then H = 100 × (1 − smoothed severity).
These are demonstration settings, not motor manufacturer limits.
R uses the existing project thresholds: LOW at H ≥70 (green), MED at H ≥40
(yellow), otherwise HIGH (red). WAIT is yellow; a sensor fault blinks yellow.
H is unavailable until all sensors and the running reference are usable.

The existing C++ regression estimates time to **H=20** from one-minute health
observations, using actual elapsed minutes rather than accelerated playback cycles.
It requires at least five samples, decline greater than 0.05 health points/minute,
and R² ≥0.25. The display reports flat/improving/low-confidence states explicitly.
A threshold crossing is shown as a zero trend projection, not proof the motor has
physically failed. Unavailable data clears the history rather than retaining a
stale remaining-life value. The projection is adjusted for time since the latest
observation and can change as measured conditions change.

This is a conditional health-trend projection, **not a trained or validated physical
motor-lifetime predictor**. The synthetic Random Forest and its saved accuracy
remain separate from this hardware condition assessment. The KUKA experiments are
also separate. Numerical H/R/RUL must be checked on the bench with the actual rig.

## Simulator

```sh
pio run -e esp32demo
```

Wokwi points to `.pio/build/esp32demo/firmware.bin`, preserving the virtual controls.
Its existing 20×4 simulated LCD uses only the first two rows; it does not emulate
the physical sensors. The physical build is `.pio/build/esp32dev/firmware.bin`.
In the replay, RUL is in cycles; in the physical build it is in minutes.

Canonical source lives in `embedded/`. To refresh the Arduino delivery after a
source change, run `python3 tools/prepare_arduino.py` from this project directory.
