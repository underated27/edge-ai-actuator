# 5 V DC motor: three-sensor dataset

This dataset package is specific to the supplied **5 V motor**, user-reported
**90–400 RPM operating range, maximum 500 RPM**, ADXL345, ACS712-5A and DS18B20.
It is independent of the KUKA and original 1 kHz synthetic-fault pipelines.

There are two distinct sources. The supplied starter dataset is **synthetic**.
The recorder collects **measured** data from the user's actual motor. These sources
have explicit origin fields and separate directories; neither may be relabelled as
the other. No measured motor data has been acquired by creating these files.

## Delivered starter data

`data/motor5v/synthetic_v1/` contains 120 two-minute runs: eight virtual motor
profiles × five operating conditions × three repetitions. There are **14,400
one-second sensor windows** and **1,440,000 simulated sample instants** at 100 Hz.
Temperature has one observation per second, not 100 independent measurements.
One repetition per condition/profile uses the 500 RPM upper case; other running
repetitions use the supplied 90–400 RPM range. Stopped runs have simulated RPM zero.

| File | Purpose |
|---|---|
| `windows.csv` | All one-second observations, labels, provenance and quality flags |
| `raw/*.npz` | Simulated acceleration XYZ, current/ADC and temperature for each run |
| `train.npz`, `validation.npz`, `test.npz` | Explicit three-column feature matrices and target labels |
| `manifest.json` | Assumptions, feature names, run hashes, partitions and counts |

The feature matrices use exactly these columns, in order:

1. `vibration_rms_m_s2`: gravity-removed dynamic vector acceleration RMS.
2. `current_magnitude_a`: absolute value of signed one-second mean current.
3. `temperature_c`: DS18B20-style temperature sample.

The `current_magnitude_a` feature is **not current RMS**. It matches the live
firmware's mean-current calculation. The current waveform is retained separately.
Raw acceleration is `[seconds,100,3]`; raw current and ADC are `[seconds,100]`;
temperature is `[seconds]`. No interpolation makes temperature a high-rate signal.
Vibration uses the live code's gravity recurrence `g += 0.02*(a-g)` before RMS.
Acceleration quantization uses the installed Adafruit driver's 4 mg/LSB scale
(0.0392266 m/s²); this is a conversion convention, not a calibrated noise model.

| Operating label | Meaning in generated data |
|---|---|
| `stopped` | Motor excitation absent; environmental/sensor noise remains |
| `normal_running` | Assumed normal current, vibration and temperature ranges |
| `increased_load` | Simulated mean-current increase, possible vibration/heating increase |
| `increased_vibration` | Additional generic in-band excitation |
| `warmer_operation` | A simulated warmer temperature trajectory |
| `transition` | A ramp/early heating window retained for inspection, excluded from training |

Running condition scenarios begin with ten normal seconds, followed by a ramp.
Startup windows are excluded. The row's `scenario` identifies the run's intended
experiment; `condition_label` identifies the current window, so a run's healthy
beginning is not labelled as already disturbed. `training_eligible` marks the
windows exported to the split matrices. Counts by label/partition are in the manifest.

Splits hold out **entire virtual motor profiles**: five profiles/75 runs for training,
one profile/15 runs for validation, two profiles/30 runs for testing. No run, repeat
or virtual motor crosses partitions. All five actual condition labels are present
in each supplied split. This does not establish real-motor generalization.

### What is assumed

Voltage/RPM limits and sensor models came from the user. Actual motor current,
torque/load response, vibration amplitude, mounting, gear ratio, temperatures and
noise were not measured. `assumptions.json` records the chosen illustrative ranges.
The 100 Hz model includes a tone at simulated RPM/60 plus assumed additional
in-band excitation. It cannot establish high-frequency bearing signatures or a
faithful motor/gearbox simulation. Quantization/noise approximations are not
sensor calibration. Rated 5 V is a configuration value; no supply-voltage sensor
or tachometer is connected. `simulated_rpm` is annotation, never an input feature.

These labels are operating states, **not verified bearing wear, misalignment or
other mechanical failure causes**. There are no physical failure events or
measured remaining-life targets. `rul_target_minutes` is intentionally blank and
`failure_observed` false. H, R and the firmware's projected RUL are not training labels.

Use this data to develop the processing/training/export interface. Do not present
synthetic-only accuracy as accuracy on the real motor or use it to validate RUL.
The new dataset does not retrain or replace either existing deployed model.

## Reproduce

Run from the repository root, using its Python environment:

```sh
.venv/bin/python -m motor5v.generate --output data/motor5v/synthetic_v2
```

The generator refuses an existing output directory. Assumptions can be changed in
a separate configuration file and supplied with `--config`. Keeping the seed and
configuration gives identical numerical sensor observations. NumPy/SciPy versions
can affect compressed file bytes/numerics and should be recorded for reproduction.

Load training inputs without selecting target/provenance columns accidentally:

```python
import numpy as np
with np.load('data/motor5v/synthetic_v1/train.npz', allow_pickle=False) as data:
    X = data['X']           # vibration RMS, current magnitude, temperature
    y = data['y']           # operating-condition labels
    groups = data['motor_id']
```

Audit raw/summary consistency, hashes and split separation:

```sh
.venv/bin/python -m motor5v.validate data/motor5v/synthetic_v1
```

## Record actual motor data

The physical sketch has optional JSON logging. Upload the refreshed Arduino sketch
in `examples/arduino/Edge_AI_Actuator_Live/`, or compile with `pio run --project-dir hardware/live_motor -e esp32dev` before a deliberate upload.
Your wiring remains ADXL345 SDA21/SCL22, ACS712 divider GPIO34, DS18B20 GPIO4.
The motor remains stopped after boot. Zero calibration occurs with no motor current.

`j` enables one JSON sensor window per second; `q` disables it. Both commands leave
motor control and LCD behavior intact. JSON has measured inputs and validity/sample
counts only; it does not assign a ground-truth condition or physical RUL.

Install the optional serial dependency:

```sh
.venv/bin/python -m pip install -r requirements-hardware.txt
```

Example, replacing the serial-port placeholder with the actual ESP32 port:

```sh
.venv/bin/python -m motor5v.capture --port /dev/cu.YOUR_ESP32_PORT \
  --output data/motor5v/measured/normal_01 --run-id normal_01 --motor-id motor_01 \
  --condition normal_running --label-confirmed \
  --label-note 'Operator verified normal running at fixed supply, mounting and load'
```

The recorder enables JSON, then accepts commands typed in its terminal: `s` start,
`p` stop, `c` normal-reference capture, `z` stopped-current zero, `i` sensor reset,
`l` LED test. It never starts the motor automatically. Opening the serial port can
reset the board. Use one application per serial port. Close Arduino Serial Monitor
before connecting the recorder. Ctrl-C saves and exits; if the motor is running,
send `p` first. The default condition is unlabelled; unconfirmed labels are not
marked eligible for training. Recording does not require a health-score reference.

To import a saved Serial Monitor log with `j` JSON already enabled:

```sh
.venv/bin/python -m motor5v.capture --input-log my_trial.log \
  --output data/motor5v/measured/import_01 --run-id import_01 --motor-id motor_01
```

Each collection directory contains `serial.log`, `windows.csv`, and `manifest.json`.
Invalid readings are retained as blanks, never converted to normal zeros. Bad
sample coverage, settling, invalid inputs and motor-state mismatch are ineligible.
Unverified operator labels remain ineligible. Clock resets end the session so
different starts are not silently merged. Millisecond counter wrap is handled.
Real RPM remains blank because no speed sensor is present.

### Collection plan

Start with several stopped and verified normal-running sessions at the usual
operating range, repeated after separate starts and on different days. Record supply,
mounting, load and operator observations in `--label-note`; motor ID stays the same
for the same physical motor. A new run ID denotes a new independent trial. Log only
operating conditions that are actually observed/approved for the rig. Do not label
unknown wear from an LED or sensor threshold. Actual fault labels need independent
evidence; actual RUL needs observed end-of-life trajectories and failure criteria.

For model evaluation, group recordings by motor/day/session, keep adjacent windows
together, and reserve measured sessions for validation/test. With one physical
motor, cross-motor generalization cannot be assessed. Never concatenate synthetic
and measured rows and then randomly split windows.
