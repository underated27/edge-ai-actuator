<p align="center"><img src="docs/assets/project-overview.svg" alt="Edge AI Actuator: sensing, diagnosis, condition monitoring and research" width="100%"></p>

# Edge-AI Robotic Actuator Monitoring

**Fault diagnosis, sensor fusion and degradation-trend demonstrations for Python and ESP32.**

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](requirements.txt)
[![ESP32](https://img.shields.io/badge/Embedded-ESP32-222222?logo=espressif&logoColor=white)](platformio.ini)
[![Interface](https://img.shields.io/badge/Interface-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](dashboard/app.py)
[![Data](https://img.shields.io/badge/Evidence-Synthetic%20%2B%20recorded%20research-087D83)](docs/DATASETS.md)
[![Project checks](https://github.com/underated27/edge-ai-actuator/actions/workflows/ci.yml/badge.svg)](https://github.com/underated27/edge-ai-actuator/actions/workflows/ci.yml)

This embedded-systems course project monitors vibration, motor current and temperature.
Its main demonstration extracts signal features, performs a compact Random Forest
classification, and reports an explainable health index, risk and guarded remaining-useful-life
projection. The saved model runs in Python and as generated C++ on a simulated ESP32.

The repository also preserves real-sensor firmware and an isolated KUKA research pipeline.
They have different inputs and evidence: **synthetic classification accuracy is not physical
motor accuracy, and condition-index forecasts are not validated mechanical lifetime predictions.**

## Choose a project track

| Track | Start here | What it demonstrates |
|---|---|---|
| Main Python / Wokwi project | [Quick start](#quick-start) | Four synthetic mechanical conditions; 19-input healthy-reference forest; health/risk/trend/RUL |
| Live 5 V motor hardware | [Hardware guide](hardware/live_motor/README.md) | ADXL345, ACS712 and DS18B20 acquisition, operator reference, motor controls and illustrative condition rules |
| Measured KUKA research | [Research README](research/kuka/README.md) | Recorded event-state comparisons, unknown-state handling and causal condition-index forecasts |
| Standalone Arduino examples | [Example index](examples/arduino/README.md) | Sensor tests and separately labeled live/simulated-condition sketches |
| Review and presentation | [Documentation index](docs/README.md) | Reports, wiring guides, model/data cards, source walkthrough and presentation |

## Quick start

Use Python **3.12** to match the supplied scikit-learn model artifacts. A C++11 compiler
(`c++`) is required for export and numerical parity tests. Run commands from this repository root.

```sh
git clone https://github.com/underated27/edge-ai-actuator.git
cd edge-ai-actuator
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run dashboard/app.py
```

Open <http://localhost:8501>. Select **Healthy-baseline model** and retain
**Use simulator's known healthy start** for the included generated recordings. The
**Original comparison model** remains available. Both model artifacts and the default/smoke
synthetic data snapshots are included, so the first demonstration does not require retraining.

For one complete saved-run inference:

```sh
python -m pipeline --archive data/raw/default/bearing_wear_000.npz \
  --commission-simulation-start
```

The healthy-reference option is an explicit simulator assumption: each run starts at zero
severity. For measured equipment, establish an independently verified healthy reference;
do not treat an arbitrary first reading as healthy. See the [model card](docs/MODEL_CARD.md).

## Architecture

```mermaid
flowchart LR
    A[Raw vibration / current / temperature] --> B[Quality checks]
    B --> C[Causal vibration filter + Hann FFT]
    C --> D[10 sensor features + fusion]
    H[Verified healthy reference] --> E[19 classifier inputs]
    D --> E
    E --> F[30-tree Random Forest]
    D --> G[Health + risk + causal RUL]
    F --> I[Streamlit / serial / LCD]
    G --> I
```

- A cycle captures **1 second at 1,000 Hz** for vibration/current and one temperature reading.
- Logical cycle starts are **60 seconds apart**; default runs contain **100 cycles**.
- Ten sensor features plus fusion form the stable **11-value signal/health contract**.
- Eight additional measured features use a fixed healthy reference, producing **19 classifier inputs**.
- Labels: `healthy`, `bearing_wear`, `imbalance`, `misalignment`, in that exact order.
- Health is `100 * (1 - fusion)`; LOW is health >= 70, MEDIUM >= 40, otherwise HIGH.
- RUL uses recent health trend with history/fit guards; its unit is **cycles**.

Complete equations, ranges and numerical examples: [technical reference](docs/REFERENCE_MANUAL.md)
and [project report](output/pdf/Edge_AI_Actuator_Complete_Project_Report.pdf).

## Recorded model results

These are window-level **same-simulator** results, not measurements from physical actuators.

| Evaluation | Original 11-input model | Current 19-input model | Evaluation size |
|---|---:|---:|---|
| Validation | 92.125% | **95.875%** | 8 runs / 800 windows |
| Saved test split | 74.000% | **92.500%** | 8 runs / 800 windows |
| Additional seed `20261011` | 85.375% | **91.6875%** | 16 runs / 1,600 windows |
| Additional seed `20261012` | 80.000% | **88.000%** | 16 runs / 1,600 windows |

Entire runs are disjoint across training, validation and test. The healthy-reference
experiment was developed after the original test errors were known; the extra simulator
seeds are separate evidence, not an external benchmark. See [metrics](ml/artifacts/commissioned/metrics.json),
[re-evaluation](verification/accuracy_validation_20261011.json) and [limitations](docs/MODEL_CARD.md).

The saved main export checks **7,912 float32 feature vectors**, with zero observed class,
tree-path or probability discrepancies on the host C++ implementation. This verifies
checked-feature inference parity, not physical acquisition or raw-DSP timing on ESP32.

## ESP32 / Wokwi

Install PlatformIO and the Wokwi VS Code extension, then build:

```sh
python -m pip install platformio
pio run
```

In VS Code, open this repository, run **Wokwi: Start Simulator**, and use its **Wokwi Terminal**.
The existing `wokwi.toml` points to `.pio/build/esp32dev/firmware.bin`.

| Key | Action |
|---|---|
| `0`, `1`, `2`, `3` | Healthy, bearing wear, imbalance, misalignment |
| `m` | Toggle manual virtual-input mode |
| `c` | Capture independently verified healthy manual controls |
| `a` | Toggle playback |
| `n` | Pause and advance one cycle |
| `r` | Restart selected profile |
| `h` | Print help |

Manual inputs are potentiometers: vibration GPIO32 (0-1), current GPIO33 (0.8-2.2 A),
temperature GPIO34 (20-80 C). LCD uses I2C GPIO21/22; LOW/MEDIUM/HIGH LEDs use GPIO25/26/27.
Set healthy controls and press `c` before manual classification. Selecting another
profile or mode clears the reference.

The potentiometers drive a **demonstration feature adapter**. Scenario templates provide
spectral context; these controls do not physically generate a vibration spectrum.
Automatic playback is accelerated to four cycles/second while logical time remains 60 seconds/cycle.

**The live-motor target has different pins and controls.** Build it separately:

```sh
pio run --project-dir hardware/live_motor -e esp32dev
```

That command compiles only; uploading to a connected board is a separate deliberate action.
Read the [live wiring and controls](hardware/live_motor/HARDWARE_SETUP.md) before hardware use.

## Tests and reproduction

```sh
python tools/verify_repository.py
python -m pytest -q
python -m verification.integration
python -m verification.generalization --seed 20261012 --runs-per-class 4
```

GitHub Actions runs repository checks, the Python/C++ suite and compile-only firmware jobs.
Check the actual Actions result before describing remote CI as passing.

Generate a new experiment without replacing the supplied baseline:

```sh
python -m simulation.generate_dataset --output data/raw/experiment-01
python -m processing.build_dataset --source data/raw/experiment-01 \
  --output data/processed/experiment-01
python -m ml.train --dataset data/processed/experiment-01 \
  --output ml/artifacts/experiment-01
```

Existing destinations require explicit `--overwrite`. After intentionally changing a
trained model, export its matching C++ header and run parity checks before deployment.
Instructions for the 20 GB external recordings are in [DATASETS.md](docs/DATASETS.md);
they are not required to run the main demonstration or unit tests.

## Repository layout

```text
config/                Validated simulation, processing and deployment settings
simulation/            Independent synthetic runs and raw archives
processing/            Filtering, FFT, features, quality and fusion
ml/                    Training, healthy commissioning, health, RUL and C++ export
embedded/              Default Wokwi demonstration and generated forest
dashboard/             Saved-run Streamlit interface
hardware/live_motor/   Separate real-sensor firmware, wiring and host tests
motor5v/               Synthetic 5 V motor data and measured-log recorder
examples/arduino/      Preserved standalone Arduino sketches
research/kuka/         Recorded-data study and separate replay targets
data/                  Included generated datasets and credited UR3 workbook
verification/          Recorded metrics, provenance and integration checks
docs/                  Hardware assets, reports, cards and presentation
tests/                 Python and host-C++ regression tests
.github/               CI, issue forms and pull-request template
```

## Scope, data and reuse

This is an educational prototype. No industrial diagnostic performance, safety interlock,
calibrated sensor severity or measured remaining physical life is established. The research
forecast has not beaten persistence in its current held-out periods; those negative results
remain in [the research report](research/kuka/artifacts/diagnosis_forecast/SYSTEM_RESULTS.md).

Third-party datasets retain their own attribution and terms; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
The source has no selected open-source license. This repository is prepared for private use;
choose an appropriate license with all contributors before a public release.

[Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [Documentation](docs/README.md)
