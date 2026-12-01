# Project Review Guide

> This guide documents the original 11-input model and its historical verification.
> The current default has 19 inputs and requires healthy commissioning; see
> [MODEL_IMPROVEMENTS.md](MODEL_IMPROVEMENTS.md) for current results, commands and flow.


## 1. Project in one sentence

This project demonstrates an end-to-end edge condition-monitoring pipeline for a
robotic actuator: it generates repeatable vibration, motor-current, and temperature
signals; extracts diagnostic features; classifies four operating conditions with a
Random Forest; derives health, risk, trend, and Remaining Useful Life (RUL); exports
the model to C++ for an ESP32; and visualizes results in Wokwi and Streamlit.

The four labels, in their fixed deployment order, are:

1. `healthy`
2. `bearing_wear`
3. `imbalance`
4. `misalignment`

The project is an educational simulation. Its numerical assumptions are illustrative
and are not calibrated against an industrial actuator. The correct claim is that the
software pipeline and Python/C++ consistency are verified. Do not claim certified
fault-diagnosis accuracy, physically accurate degradation, or a maintenance guarantee.

## 2. A short review presentation

Use this explanation if the reviewer asks for an overview:

> The system observes three actuator signals: vibration, motor current, and
> temperature. In the full Python path, each cycle contains a one-second,
> 1,000-sample vibration window, a matching current window, and one temperature
> measurement. Cycles are logically 60 seconds apart. The software checks sensor
> quality, filters vibration from 5 to 450 Hz, computes an FFT, extracts ten sensor
> features, and appends a weighted fusion score as feature 11. A 30-tree Random
> Forest predicts healthy, bearing wear, imbalance, or misalignment. Health is
> calculated independently as 100 times one minus fusion. Risk thresholds and a
> causal linear trend over the latest 15 cycles produce an explainable RUL result.
> The trained forest is exported to fixed C++ arrays and runs on an ESP32 in Wokwi.
> Three virtual controls provide a manual demonstration, while scenario mode replays
> deterministic feature profiles. Python and C++ predictions match exactly on the
> parity set.

## 3. System architecture

```mermaid
flowchart LR
    A[Synthetic vibration/current/temperature] --> B[Quality and range checks]
    B --> C[5–450 Hz vibration filter]
    C --> D[Hann FFT and 10 sensor features]
    D --> E[Adaptive sensor fusion]
    E --> F[Canonical 11-feature vector]
    F --> G[Random Forest fault classifier]
    E --> H[Health and risk]
    H --> I[Causal trend and RUL]
    G --> J[Python dashboard / JSON]
    I --> J
    F --> K[C++ model export]
    K --> L[ESP32/Wokwi LCD, LEDs, serial JSON]
```

There are two related execution paths:

- **Full Python path:** starts with 1 kHz raw signals and performs filtering, FFT,
  feature extraction, reliability, fusion, classification, health, and RUL.
- **ESP32/Wokwi demonstration path:** starts with engineered feature templates or
  three low-rate virtual controls. It runs the exact exported classifier and the
  equivalent health/risk/RUL logic. It does not perform a real 1 kHz acquisition and
  FFT from the Wokwi potentiometers.

That distinction is central to an honest review.

## 4. Repository map

| Location | Responsibility |
|---|---|
| `config/system.yaml` | All illustrative signal, processing, fusion, risk, RUL, and model settings |
| `config/__init__.py` | Strict YAML loading and validation |
| `schema.py` | Sole source of ordered fault labels and feature names |
| `simulation/fault_models.py` | Pure in-memory signal generation through `generate_run(...)` |
| `simulation/generate_dataset.py` | Raw NPZ storage and manifest generation |
| `processing/filters.py` | Causal Butterworth vibration band-pass filtering |
| `processing/fft.py` | Hann-windowed, one-sided amplitude and mean-square power spectra |
| `processing/features.py` | Ten sensor features in canonical order |
| `processing/reliability.py` | Range, dropout, and observation-noise checks |
| `processing/fusion.py` | Sensor anomaly scores, adaptive weights, and fusion score |
| `processing/build_dataset.py` | Processed NPZ/CSV dataset and provenance manifest |
| `ml/train.py` | Run-grouped Random Forest training and saved artifacts |
| `ml/evaluate.py` | Accuracy, per-class metrics, confusion matrices, importance |
| `ml/health.py` | Classifier-independent health and risk |
| `ml/rul.py` | Causal trend fitting and guarded RUL extrapolation |
| `pipeline.py` | Stateful, end-to-end Python inference |
| `ml/export.py` | Random Forest and deployment settings export to C++ |
| `embedded/model.h` | Generated forest nodes and prediction functions |
| `embedded/firmware_config.h` | Generated timing, risk, and RUL constants |
| `embedded/firmware_logic.h` | ESP32-safe scenario/manual features, inference, health, risk, and RUL |
| `embedded/actuator_monitor.ino` | GPIO, LCD, LEDs, serial commands, ADC reads, and JSON output |
| `dashboard/` | Streamlit replay of saved raw runs through the Python pipeline |
| `diagram.json` | ESP32, LCD, LEDs, resistors, and virtual sensor circuit |
| `wokwi.toml` | Wokwi firmware and ELF paths |
| `platformio.ini` | ESP32 PlatformIO build settings and LCD library |
| `verification/integration_report.json` | Reproducible integration evidence |
| `tests/` | Simulation through deployment verification |

## 5. Timing, shapes, units, and dataset size

The sampling design is intentionally windowed:

- One cycle contains a **1-second** vibration/current capture.
- Vibration and current sample rate: **1,000 Hz**.
- Samples per vibration/current window: **1,000**.
- Temperature measurements per cycle: **1**.
- Logical interval between cycle starts: **60 seconds**.
- Cycles per run: **100** (`0` through `99`).
- Elapsed time in a run: **0 through 5,940 seconds**.
- Runs per condition: **12**.
- Conditions: **4**.
- Total runs: **48**.
- Total processed rows: **4,800**.
- Default random seed: **42**.

Raw run shapes are:

| Array | Shape | Unit / meaning |
|---|---:|---|
| `vibration` | `(100, 1000)` | arbitrary amplitude |
| `current` | `(100, 1000)` | ampere |
| `temperature` | `(100,)` | degrees Celsius |
| `cycle` | `(100,)` | integer cycle index |
| `elapsed_seconds` | `(100,)` | seconds |
| `severity` | `(100,)` | simulation annotation from 0 to 1 |

Severity is never passed to the classifier. Healthy severity is always zero. A
faulty run retains its fault label at every cycle while its severity rises
monotonically from zero to one. This deliberately keeps early ambiguous fault
windows in the dataset rather than relabeling them healthy.

## 6. Synthetic signal generation

Each run independently samples:

- load from `0.8–1.2`;
- ambient temperature from `22–30 °C`;
- baseline amplitude scale from `0.85–1.15`;
- noise scale from `0.8–1.3`;
- shaft frequency around `30 Hz`, with `±2 Hz` variation.

### 6.1 Vibration

The simplified vibration signal contains:

```text
scale × load × [
    (0.12 + fault fundamental gain × severity) × sin(shaft angle)
  + (0.02 + fault harmonic gain × severity) × sin(2 × shaft angle)
  + severity × (fault broadband gain × high-frequency noise
                + fault impact gain × resonant impacts)
] + measurement noise
```

The base vibration-noise standard deviation is `0.035` times the run noise scale.
Bearing broadband begins at `180 Hz`. Bearing impacts use a Poisson rate of `20 Hz`,
an exponentially decaying `320 Hz` resonant kernel, and a decay constant of `0.008 s`.

Fault effects at severity one are:

| Condition | 1× gain | 2× gain | Broadband gain | Impact gain |
|---|---:|---:|---:|---:|
| healthy | 0 | 0 | 0 | 0 |
| bearing wear | 0.04 | 0.02 | 0.22 | 0.70 |
| imbalance | 0.45 | 0.03 | 0 | 0 |
| misalignment | 0.13 | 0.38 | 0 | 0 |

This creates the intended aggregate signatures:

- imbalance increases the shaft-frequency, or 1×, vibration component;
- misalignment increases the 2× harmonic;
- bearing wear increases broadband high-frequency energy and irregular impacts.

### 6.2 Motor current

Current contains a load-scaled `1.2 A` baseline, `0.08 A` shaft-frequency ripple,
fault/load response, and Gaussian noise with base standard deviation `0.04 A`.

Fault current gains at severity one are:

| Condition | Added current gain |
|---|---:|
| healthy | 0 A |
| bearing wear | 0.35 A |
| imbalance | 0.24 A |
| misalignment | 0.40 A |

The distributions intentionally overlap. Current alone should not perfectly identify
a fault.

### 6.3 Temperature

The initial thermal state is:

```text
ambient + 8 °C × load
```

The thermal target includes the previous cycle's fault-dependent heat. The state
approaches that target using a first-order lag:

```text
alpha = 1 - exp(-60 / 240)
thermal = thermal + alpha × (target - thermal)
```

The time constant is `240 seconds`; measurement noise has a base standard deviation
of `0.15 °C`. Fault temperature gains at severity one are `13 °C` for bearing wear,
`7 °C` for imbalance, and `10 °C` for misalignment.

### 6.4 Optional corruption

Noise injection and sensor dropout are supported but disabled in the default config:

- `noise_probability = 0.0`;
- `dropout_probability = 0.0`;
- injected noise multiplier = `8.0`.

Dropouts become `NaN`. Corruption events are stored as metadata and never become
model features. Separate random streams ensure enabling corruption does not alter the
underlying clean signal.

## 7. Filtering and FFT

Vibration passes through a causal Butterworth band-pass filter:

- prototype order: `2`;
- effective band-pass implementation: two second-order sections;
- low cutoff: `5 Hz`;
- high cutoff: `450 Hz`;
- Nyquist frequency: `500 Hz` at the 1,000 Hz sample rate.

The FFT removes the mean and applies a Hann window. It returns one-sided amplitude
and mean-square power with window-gain compensation. The low band is `[5, 180) Hz`
and the high band is `[180, 450] Hz`.

With a one-second, 1,000-sample window, frequency-bin spacing is `1 Hz`. Dominant
frequency is the strongest in-band bin; there is no sub-bin interpolation.

## 8. Canonical feature vector

Feature order is defined once in `schema.py` and generated into `embedded/model.h`.
Changing the order without retraining/exporting would feed the wrong values into tree
splits, so schema checks and tests reject mismatches.

| Index | Feature | Calculation / unit |
|---:|---|---|
| 0 | `vib_rms` | square root of mean filtered vibration squared |
| 1 | `vib_peak` | maximum absolute filtered vibration |
| 2 | `crest_factor` | vibration peak divided by RMS |
| 3 | `dominant_frequency` | strongest 5–450 Hz FFT bin, Hz |
| 4 | `low_band_energy` | summed mean-square FFT power from 5 to below 180 Hz |
| 5 | `high_band_energy` | summed mean-square FFT power from 180 through 450 Hz |
| 6 | `current_rms` | square root of mean current squared, A |
| 7 | `current_mean` | arithmetic mean current, A |
| 8 | `temperature` | measured temperature, °C |
| 9 | `temperature_slope` | temperature difference / actual elapsed seconds, °C/s |
| 10 | `fusion_score` | weighted sensor anomaly, 0–1 |

The first temperature slope in a run is zero with an explicit “history unavailable”
flag. The flag is metadata, not a classifier feature.

### Observed clean default-dataset ranges

These are observed values, not guaranteed hardware limits:

| Feature | Minimum | Maximum | Mean |
|---|---:|---:|---:|
| vibration RMS | 0.07224 | 0.53584 | 0.18450 |
| vibration peak | 0.16590 | 2.52958 | 0.48234 |
| crest factor | 1.56023 | 7.53563 | 2.69677 |
| dominant frequency | 28 Hz | 63 Hz | 34.6879 Hz |
| low-band energy | 0.004533 | 0.285622 | 0.038327 |
| high-band energy | 0.000316 | 0.121318 | 0.004524 |
| current RMS | 0.97679 A | 1.82171 A | 1.36351 A |
| current mean | 0.97502 A | 1.82009 A | 1.36157 A |
| temperature | 28.389 °C | 51.159 °C | 37.491 °C |
| temperature slope | -0.01436 °C/s | 0.01623 °C/s | 0.001225 °C/s |
| fusion score | 0 | 0.99330 | 0.28557 |

## 9. Sensor reliability and dropout handling

Quality checks use observations only; they never inspect the fault label, severity,
or corruption metadata.

Hard valid ranges are:

- vibration samples: `-10 to 10` arbitrary units;
- current samples: `-10 to 10 A`;
- temperature: `-40 to 150 °C`.

A nonfinite or out-of-range sample makes that sensor unusable for the whole cycle.
Noise heuristics are:

- vibration noise estimated from FFT power in the quiet `80–160 Hz` band, tolerance
  `0.07`;
- current noise estimated from second differences, tolerance `0.08 A`;
- absolute temperature rate tolerance `0.05 °C/s`.

Inside tolerance, reliability is one. Above tolerance:

```text
reliability = (limit / estimate)²
```

An unusable sensor receives reliability zero. Temporary zeros are used only inside
strict numerical functions; its returned feature group is restored to `NaN`. There
is no hidden healthy-value imputation. Fusion can continue from remaining sensors,
but fault classification requires all 11 finite features and positive reliability
for every sensor group.

## 10. Fusion, health, and risk

Each sensor receives an anomaly score by clipping a feature between a normal and a
severe anchor:

```text
normalized anomaly = clip((value - normal) / (severe - normal), 0, 1)
```

| Evidence | Normal anchor | Severe anchor |
|---|---:|---:|
| vibration RMS | 0.10 | 0.40 |
| high-band energy | 0.001 | 0.040 |
| current RMS | 1.25 A | 1.80 A |
| temperature | 35 °C | 50 °C |
| positive temperature slope | 0.002 °C/s | 0.025 °C/s |

Vibration anomaly is the maximum of RMS and high-band anomaly. Temperature anomaly
is the maximum of absolute temperature and positive-rise anomaly. A falling
temperature does not add degradation anomaly.

Base weights are:

- vibration: `0.50`;
- current: `0.30`;
- temperature: `0.20`.

Effective raw weight is base weight times reliability. Available raw weights are
renormalized to sum to one. Fusion is their weighted anomaly sum and is clipped to
`0–1`. With all reliabilities equal to one:

```text
fusion = 0.5 × vibration anomaly
       + 0.3 × current anomaly
       + 0.2 × temperature anomaly
```

Health is deliberately independent of classifier probabilities:

```text
health = clip(100 × (1 - fusion), 0, 100)
```

Risk boundaries are inclusive at their healthier side:

| Health | Risk | LED |
|---:|---|---|
| `70–100` | LOW | green, GPIO 25 |
| `40 to <70` | MEDIUM | yellow, GPIO 26 |
| `<40` | HIGH | red, GPIO 27 |

This separation is useful: the classifier answers **what condition resembles the
input**, while fusion/health answer **how abnormal or degraded the sensed state is**.

## 11. RUL logic

RUL is a guarded linear projection, measured in cycles. It is not produced by the
Random Forest.

The algorithm:

1. Keeps at most the latest `15` health samples.
2. Uses current and past data only; future cycles never enter the estimate.
3. Requires at least `5` valid samples.
4. Fits health against cycle with ordinary least squares.
5. Treats slope magnitude below `0.05 health points/cycle` as flat.
6. Requires `R² >= 0.25` for a degrading projection.
7. Defines failure as health `<=20`.
8. Solves the fitted line for the cycle at health 20.
9. Returns `RUL = predicted failure cycle - current cycle` only if positive.

Possible statuses are:

| Status | Meaning |
|---|---|
| `INSUFFICIENT_DATA` | fewer than five recent valid health values |
| `CURRENT_HEALTH_UNAVAILABLE` | latest fusion/health is unavailable |
| `ALREADY_FAILED` | health is already at or below 20; RUL is zero |
| `FLAT_TREND` | degradation is too small to project |
| `IMPROVING_TREND` | health is increasing rather than degrading |
| `LOW_CONFIDENCE` | degrading slope exists but linear fit has R² below 0.25 |
| `FAILURE_PREDICTED_IN_PAST` | extrapolated crossing is not in the future |
| `AVAILABLE` | future positive cycle estimate passed every guard |

Changing a Wokwi control suddenly can create a steep temperature slope or health
step. RUL becomes meaningful only after a consistent multi-cycle trend.

## 12. Machine-learning model

The classifier is `RandomForestClassifier` with:

- 30 trees;
- maximum tree depth 6;
- minimum 2 samples per leaf;
- fixed random state 42;
- single-threaded training for predictable behavior.

The 12 runs in each class are split by whole run ID:

- 8 runs/class for training: 32 runs, 3,200 cycles;
- 2 runs/class for validation: 8 runs, 800 cycles;
- 2 runs/class for test: 8 runs, 800 cycles.

No cycle from one run appears in more than one partition. This prevents neighboring
windows from the same synthetic trajectory leaking into both training and testing.
All clean default rows are classifier-ready.

### Evaluation

| Partition | Accuracy | Macro F1 | Rows |
|---|---:|---:|---:|
| validation | 92.125% | 92.127% | 800 |
| held-out test | 74.000% | 74.272% | 800 |

Held-out test per-class results:

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| healthy | 0.7463 | 0.5000 | 0.5988 |
| bearing wear | 1.0000 | 0.9150 | 0.9556 |
| imbalance | 0.8038 | 0.8400 | 0.8215 |
| misalignment | 0.5146 | 0.7050 | 0.5949 |

Held-out confusion matrix, rows actual and columns predicted in canonical order:

| Actual \ predicted | healthy | bearing wear | imbalance | misalignment |
|---|---:|---:|---:|---:|
| healthy | 100 | 0 | 0 | 100 |
| bearing wear | 6 | 183 | 1 | 10 |
| imbalance | 9 | 0 | 168 | 23 |
| misalignment | 19 | 0 | 40 | 141 |

The validation/test gap and healthy–misalignment confusion show sensitivity to
run-to-run variation. The appropriate conclusion is that the model demonstrates the
pipeline and identifies bearing wear strongly in this synthetic dataset, but it needs
more varied and real measurements before deployment.

### Feature importance

Random Forest impurity importance ranks the evidence as follows:

| Rank | Feature | Importance |
|---:|---|---:|
| 1 | crest factor | 0.20177 |
| 2 | high-band energy | 0.19559 |
| 3 | dominant frequency | 0.15765 |
| 4 | low-band energy | 0.12459 |
| 5 | vibration RMS | 0.09738 |
| 6 | vibration peak | 0.09540 |
| 7 | temperature | 0.04820 |
| 8 | current mean | 0.02678 |
| 9 | current RMS | 0.02652 |
| 10 | fusion score | 0.02575 |
| 11 | temperature slope | 0.00037 |

Importance describes how this fitted forest used its synthetic training data. It is
not causal importance and should not be generalized to every actuator.

## 13. Python inference path

`ActuatorMonitor` loads the saved model only after verifying the manifest, canonical
schema, run splits, model type, and SHA-256 checksum. For each chronological window:

1. validate cycle and elapsed time;
2. assess sensor reliability;
3. filter vibration and compute the FFT;
4. extract the ten sensor features;
5. compute adaptive fusion as feature 11;
6. classify only when the complete row is ready;
7. calculate health and risk from fusion;
8. add the result to causal history and estimate RUL;
9. commit temperature/history state only after successful processing.

This transactional ordering prevents a failed input from partially corrupting the
monitor's history.

## 14. C++ export and parity

`ml/export.py` converts every trained decision tree into constant C++ node arrays.
`embedded/model.h` contains:

- the generated feature enum and names;
- canonical fault-label order;
- tree nodes and leaf class counts;
- `predict(...)` and `predict_proba(...)` functions;
- finite-input and feature-count checks.

The exported model contains 30 trees and 1,472 nodes. It is compiled as C++11. The
integration report compares 400 scenario vectors and reports:

- class mismatches: `0`;
- tree-leaf mismatches: `0`;
- maximum probability error: `0.0`.

This verifies implementation parity for the checked vectors. It does not measure
real-time latency or prove performance on physical sensors.

## 15. ESP32/Wokwi hardware map

| Component | ESP32 connection | Purpose |
|---|---|---|
| 20×4 I²C LCD SDA | GPIO 21 | display data |
| 20×4 I²C LCD SCL | GPIO 22 | display clock |
| green LED through 220 Ω | GPIO 25 | LOW risk |
| yellow LED through 220 Ω | GPIO 26 | MEDIUM risk |
| red LED through 220 Ω | GPIO 27 | HIGH risk |
| vibration potentiometer SIG | ADC GPIO 32 | normalized vibration control |
| current potentiometer SIG | ADC GPIO 33 | current control |
| temperature potentiometer SIG | ADC GPIO 34 | temperature control |
| UART TX/RX | Wokwi Serial Monitor | commands and JSON |

The LCD address is `0x27`. ADC resolution is explicitly set to 12 bits, giving raw
counts from `0` to `4095` in the ESP32 sketch.

### Startup behavior

1. Initialize serial at 115,200 baud.
2. Set 12-bit ADC resolution.
3. Initialize I²C and the LCD.
4. Run a visible green/yellow/red LED self-test.
5. Print commands and limitations.
6. Select healthy automatic scenario mode and emit cycle zero.
7. Continue at four displayed cycles per wall-clock second.

The accelerated 250 ms playback interval changes presentation speed only. Logical
elapsed time still advances by 60 seconds per cycle.

### Serial controls

| Key | Function |
|---|---|
| `0` | select/reset healthy template |
| `1` | select/reset bearing-wear template |
| `2` | select/reset imbalance template |
| `3` | select/reset misalignment template |
| `m` | toggle automatic/manual sensor mode and reset history |
| `n` | pause and advance one cycle |
| `a` | toggle automatic playback |
| `r` | restart current scenario/template |
| `h` or `?` | print help |

### LCD rows

1. `A` or `M`, selected template, and cycle;
2. predicted fault;
3. health percentage and risk;
4. RUL cycles or an explanatory status.

Before setting an LED, firmware clears all three outputs. It then activates only the
LED matching LOW, MEDIUM, or HIGH, preventing multiple steady risk indications.

## 16. Automatic Wokwi mode

Automatic mode uses start/end feature vectors taken from seeded synthetic run `000`
for each condition and linearly interpolates them over 100 cycles. This keeps the
firmware demonstration compact; it does not store 400 full rows or raw waveforms.

The selected scenario is demonstration ground truth. It is never passed as an input
to the Random Forest. Therefore early degraded runs can correctly be predicted as
healthy when their features remain indistinguishable from healthy operation.

## 17. Manual Wokwi sensor mode

Type `m` to enter manual mode. All history resets, playback resumes, and the three
controls are read at each inference cycle.

### Direct mappings

For raw ADC value `adc`:

```text
normalized = adc / 4095
vibration input = normalized                         range 0–1
current = 0.8 + 1.4 × normalized                    range 0.8–2.2 A
temperature = 20 + 60 × normalized                  range 20–80 °C
```

### Engineered-feature adapter

The classifier expects 11 engineered values, so three ADC readings alone cannot be
sent directly to the forest. `manual_sensor_features(...)` performs an explicit demo
mapping:

- vibration RMS = `0.08 + 0.45 × vibration input`, range `0.08–0.53`;
- crest factor and dominant frequency come from the selected scenario template;
- vibration peak = mapped RMS × template crest factor;
- low/high band energies retain the template ratio and scale approximately with RMS²,
  capped at 25× template energy;
- current mean is the mapped current;
- current RMS is mean plus the small template ripple-RMS offset;
- temperature is the mapped temperature;
- temperature slope is `(current temperature - previous temperature) / 60`;
- fusion is recomputed from the same anomaly anchors and `0.5/0.3/0.2` weights.

Commands `0–3` in manual mode select spectral context. For example, imbalance uses a
1×-dominated template, misalignment uses the 2× template, and bearing wear provides
the high-band/impact context. The controls still determine live vibration magnitude,
current, and temperature.

This adapter is correctly described as a control-layer demonstration. A
potentiometer cannot generate a physical vibration waveform or measured spectrum.
A real device would replace it with accelerometer sampling, current acquisition,
temperature acquisition, filtering, FFT, quality assessment, and feature extraction.

### Serial JSON fields

Every cycle reports:

- mode and selected scenario/template;
- cycle and logical elapsed seconds;
- vibration input, current in amperes, and temperature in °C;
- predicted fault and four canonical class probabilities;
- fusion score, health score, and risk;
- trend, RUL status, RUL cycles, slope, and R².

## 18. Streamlit dashboard

Launch from the project root:

```sh
source .venv/bin/activate
streamlit run dashboard/app.py
```

Open `http://localhost:8501` if it does not open automatically.

The dashboard:

- discovers raw datasets only through validated manifests;
- selects condition, run, and cycle;
- causally replays the selected saved run through the Python monitor;
- shows predicted fault, health, risk, RUL, probabilities, and fusion weights;
- plots health against the failure threshold;
- plots raw/filtered vibration and the selected-cycle FFT;
- shows reliability, usability, and all 11 features.

The current dashboard replays saved NPZ data. It does not ingest the live Wokwi UART
stream. Wokwi live results are viewed on its LCD, LEDs, and serial terminal.

## 19. Provenance and leakage prevention

Each raw run has a unique run ID, seed, archive path, fault annotation, run-level
parameters, and corruption metadata in `manifest.json`. Processed data records source
hashes, source manifest, library versions, row boundaries, readiness, reliability,
weights, and configuration. Model artifacts record feature/class order, split run IDs,
dataset hash, model hash, and versions.

Important leakage controls:

- fault severity is an annotation, never a feature;
- fault label is a target, never a feature;
- corruption metadata is never a feature;
- train/validation/test split complete run IDs, not random windows;
- fixed fusion anchors are configured before evaluation, not fitted to held-out data;
- processing resets causal temperature history between runs;
- RUL uses only current and previous cycles.

## 20. Verification evidence

The current complete test suite reports **284 passed**. It covers:

- configuration rejection and migration;
- deterministic generation, shapes, timing, seeds, severity, and corruption;
- filter and FFT behavior;
- feature formulas and chunked causal equivalence;
- reliability, dropout, and adaptive fusion;
- serialization, manifests, checksums, and overwrite protection;
- run-grouped model splits and metrics;
- health/risk boundary behavior;
- RUL statuses, thresholds, causality, and history limits;
- Python pipeline state and JSON;
- model export and C++ parity;
- firmware scenarios and manual sensor mapping;
- dashboard data and app smoke behavior;
- four-condition integration and dropout recovery.

The current PlatformIO build succeeds with:

- RAM: `22,280 / 327,680 bytes` = `6.8%`;
- flash: `347,757 / 1,310,720 bytes` = `26.5%`.

Selected integration endpoints from run `000` are:

| Condition | Final prediction | Health | Risk | RUL result |
|---|---|---:|---|---|
| healthy | healthy | 96.82 | LOW | flat trend, unavailable |
| bearing wear | bearing wear | 36.70 | HIGH | degrading but low confidence |
| imbalance | imbalance | 26.85 | HIGH | 26.85 cycles |
| misalignment | misalignment | 47.25 | MEDIUM | 38.52 cycles |

RUL being unavailable is a valid guarded result, not a program failure.

## 21. Commands to demonstrate the project

```sh
cd .
source .venv/bin/activate

# Verify all software
python -m pytest -q

# Regenerate data only when intended; existing destinations require --overwrite
python -m simulation.generate_dataset
python -m processing.build_dataset

# Train only when intended; this changes the saved model
python -m ml.train --feature-mode raw

# Run one saved raw archive through the complete Python monitor
python -m pipeline --model ml/artifacts/default --archive data/raw/default/bearing_wear_000.npz

# Build ESP32 firmware, then start Wokwi from VS Code
pio run

# Open the saved-run dashboard
streamlit run dashboard/app.py
```

Do not retrain immediately before a review unless regeneration is part of the planned
demo. The repository already contains the model, generated header, and evidence that
were tested together.

## 22. Recommended live review sequence

1. Open `config/system.yaml` and show timing, thresholds, and explicit assumptions.
2. Open `schema.py` and point to the single canonical feature order.
3. Show one raw NPZ/manifest and explain run IDs and grouped splitting.
4. Launch Streamlit and compare healthy, bearing wear, imbalance, and misalignment.
5. Show the FFT: imbalance around 1×, misalignment around 2×, bearing high-frequency
   energy. Describe these as seeded simulation behavior.
6. Open Wokwi, observe the LED self-test, LCD, and automatic healthy playback.
7. Select `1`, `2`, and `3` to demonstrate automatic feature trajectories.
8. Type `m`, change the three controls, and show matching JSON/LCD/LED responses.
9. Explain why the scenario still supplies spectral context in manual mode.
10. End with test count, exact C++ parity, memory use, held-out accuracy, and limits.

## 23. Likely review questions and answers

### Why use three sensors?

Vibration is sensitive to mechanical signatures, current reflects electrical/load
response, and temperature captures slower thermal degradation. Their overlap makes
fusion more robust than a single channel in the simulation.

### Why Random Forest?

It handles nonlinear feature interactions, needs no feature scaling, produces class
probabilities, is small at 30 trees/depth 6, and can be exported as deterministic
comparisons and leaf counts for an ESP32.

### Why not feed raw samples to the forest?

The forest expects one compact row per cycle. Filtering and engineered features
compress 2,001 raw sensor values into interpretable vibration, current, temperature,
and fusion evidence suitable for a small embedded classifier.

### Why does health not use class probability?

Class probability expresses relative classifier support among fault labels. It is
not a calibrated degradation measure. Fusion has explicit anomaly anchors, so health
is calculated transparently from fusion instead.

### Why is RUL in cycles?

The data are discrete inspection cycles. One configured cycle corresponds to 60
seconds between window starts, but the model reports cycles to avoid implying more
physical time accuracy than the simulation supports.

### Why can early faulty samples be predicted healthy?

Fault severity begins at zero, and the run keeps its fault annotation. Early sensor
values can be physically indistinguishable from healthy values. This is intentional
and prevents target information from being encoded into the inputs.

### Why does RUL sometimes say unavailable?

The estimator refuses to extrapolate without enough history, a sufficiently negative
slope, a reasonable linear fit, and a future threshold crossing. Refusal is safer and
more honest than always printing a number.

### Why does Wokwi use potentiometers?

Wokwi has basic analog controls, but they cannot emulate a sampled accelerometer
waveform. Potentiometers let a reviewer change sensor levels interactively. The
adapter explicitly retains a deterministic spectral template for the unavailable FFT
information.

### Is the ESP32 doing full raw-signal DSP?

No. The current ESP32 demo performs engineered-feature adaptation, Random Forest
inference, health/risk, and RUL. The full raw-signal filter/FFT pipeline is verified
in Python. Porting and timing the DSP on target is future work.

### Why is test accuracy lower than validation accuracy?

Whole runs are held out, so different sampled load, ambient, shaft speed, baseline,
and noise expose generalization limits. The test confusion matrix shows substantial
healthy/misalignment overlap. More diverse simulated runs and real labeled data are
needed; the result should not be presented as production performance.

### How is leakage avoided?

Runs, not windows, are split. Severity, labels, run metadata, and corruption records
never enter the feature matrix. All causal state resets at run boundaries, and RUL
uses past data only.

### What would be required for real hardware?

Select and calibrate an accelerometer, current sensor, and temperature sensor; define
anti-alias filtering and synchronized sampling; port or validate DSP timing; collect
representative labeled runs across loads and environments; recalibrate thresholds;
retrain with grouped equipment-level splits; validate probability calibration and
RUL against actual failures; test sensor faults; and perform safety and maintenance
validation appropriate to the actuator.

## 24. Statements to avoid during review

Avoid saying:

- “The potentiometer simulates a real vibration spectrum.”
- “74% test accuracy is sufficient for industrial deployment.”
- “The Random Forest predicts RUL.”
- “A class probability is the health score.”
- “Every cycle represents continuous 60-second waveform recording.”
- “The model has been tested on real machinery.”

Say instead:

- the controls demonstrate the embedded inference interface;
- the full Python path produces spectra from simulated 1 kHz windows;
- the Random Forest predicts the fault class;
- fusion produces health and risk;
- recent health trend produces a guarded RUL projection;
- results demonstrate software integration on illustrative synthetic data.

## 25. Current limitations and sensible next work

1. Replace synthetic assumptions with measured actuator data.
2. Increase run/equipment diversity and investigate the validation/test gap.
3. Calibrate anomaly anchors and risk thresholds using training data only, then freeze
   and independently validate them.
4. Port and benchmark acquisition, filtering, FFT, quality, and feature extraction on
   the target ESP32.
5. Add real sensor drivers and sampling/anti-alias design.
6. Validate robustness to drift, sensor bias, disconnection, saturation, and load
   changes not represented during training.
7. Evaluate probability calibration and alternative compact models.
8. Validate RUL against run-to-failure measurements rather than illustrative fusion
   trends.
9. If needed, connect live ESP32/Wokwi serial JSON to a dashboard transport layer.
