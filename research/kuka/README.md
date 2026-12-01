# KUKA multisensor TinyML research pilot

The project retains the title **Edge AI Based Robotic Actuator Fault Diagnosis and
Degradation Prediction**. The new [system results](artifacts/diagnosis_forecast/SYSTEM_RESULTS.md)
describe supported-state diagnosis and a causal 150-minute condition-indicator
forecast. The original anomaly experiment below remains unchanged.

This isolated experiment retains vibration, current and temperature. It compares
complete-input and sensor-loss behavior with explicit data provenance, day-blocked
splits and a frozen protocol. It does not replace the production model or the
current physical-motor demonstration.

## Flow

Publisher MAT recording → separate modality clocks → anti-aliased bandwidth
variants → 57 named sensor features per motion → healthy training references →
single-sensor / fusion / forest comparisons → six-motion fingerprint decision →
held-out evaluation → C++ feature-input export and ESP32 replay.

The feature vector contains six acceleration axes, two diagnostic current channels
and joint/ambient temperatures. Joint-6 current is a recording trigger and is not
an input. Motion and speed choose a reference context; timestamps, phase labels
and source sampling rates do not enter the detector.

The 10.24 kHz, 3.2 kHz and 100 Hz variants use the same record splits. The 100 Hz
variant also limits current bandwidth to 100 Hz. Temperature is summarized at its
native 1 Hz rate. Features describe completed recorded motions of differing
durations, not a validated one-second streaming decision.

## Reproduce

Run these commands from `edge-ai-actuator` using its environment:

```sh
# Optional if the verified reference subset is already present:
.venv/bin/python -m research.kuka.fetch_reference --output '../Datasets/November 2022 reference'
.venv/bin/python -m research.kuka.features
.venv/bin/python -m research.kuka.experiment
.venv/bin/python -m research.kuka.export
.venv/bin/python -m research.kuka.report
.venv/bin/python -m pytest tests/test_kuka_research.py -q
```

The reference fetcher selects one middle recording on each of 24 calendar-spaced
November days, independently of sensor values or model results. It caps selected
MAT data at 2.2 GB and refuses a full-archive fallback. HTTP ranges, ZIP CRC and
SHA-256 checks support reproducibility. Download chunks are cached for resumption.
The public archive remains on the publisher's server; it is not downloaded whole.

`artifacts/feature_manifest.json` records sensor names, source hashes, the adapter
version and event-phase provenance. Training refuses to proceed without at least
12 healthy reference days at the high acquisition rate. `protocol.lock.json`
prevents silently changing the protocol in the same experiment output directory.
Use a separately versioned output for a changed protocol.

## What the comparisons establish

Global fusion shares one normal reference across motions. Fixed fusion uses a
separate reference for each joint-motion/speed context. Conditioned fusion further
corrects vibration/current against operating temperatures using healthy training
data; temperature also remains an independent detector input. Reliable fusion
renormalizes weights when a modality is unusable and requires at least two usable
modalities. This availability gate does not establish that a noisy but finite
sensor is trustworthy.

The fixed weights are vibration 0.5, current 0.3 and temperature 0.2. Model settings,
bandwidths, reference policy, comparison margin and calibration target are fixed in
`protocol.json`. No method is selected by its final test score. Normal-only models
and the supervised Random Forest have different label budgets, documented in the
results. Unknown physical fault types and real RUL are not inferred.

The source labels are suggested experimental event phases. October 2022 is the
healthy phase; the supplied June and October 2023 records are post-crash. Additional
November healthy recordings remove the perfect source-rate/label association in
the high-rate subset, but do not eliminate temperature or calendar confounds.

## Review the output

Read `artifacts/RESEARCH_RESULTS.md` first. `results.json` contains every method,
bandwidth, source-rate subset, temperature regime, speed view, coverage and
corruption comparison. Thresholds use only healthy calibration fingerprints.
Day-block bootstrap intervals describe uncertainty within this limited subset.
All motions from one fingerprint and all records from one day share a partition.

For the read-only comparison dashboard:

```sh
.venv/bin/streamlit run research/kuka/dashboard.py
```

Select the bandwidth, test subset and synthetic sensor-loss case. This viewer does
not run the motor or change trained models. `KUKA_RESEARCH_ARTIFACTS` can point to
a separate experiment output directory.

The no-control-XY comparison excludes the two channels flagged by the publisher
for a later acquisition/sensor step change. Noise and missing-sensor tests operate
on extracted features and are marked synthetic. They do not simulate all real
sensor failure mechanisms.

## ESP32 replay

After export, build with PlatformIO:

```sh
pio run --project-dir research/kuka
```

The separate Arduino sketch replays four held-out feature routines through the
100 Hz candidate. It has no motor-control pins and prints `feature_replay` in its
outputs. It is not the live acquisition firmware, and this experiment does not
flash the board. Recorded KUKA features cannot validate physical BO-motor faults.
Raw DSP, acquisition timing and energy must be measured separately before making
end-to-end TinyML deployment claims.

## Diagnosis and degradation-proxy extension

```sh
.venv/bin/python -m research.kuka.system
.venv/bin/python -m research.kuka.system_export
.venv/bin/python -m research.kuka.system_report
.venv/bin/python -m pytest tests/test_kuka_system.py -q
```

The dashboard adds two tabs. Supported-state diagnosis reports healthy-reference
or post-crash experimental states, unknown, ambiguous or unavailable; its model
scores are not calibrated mechanical-fault probabilities. Missing modalities do
not get imputed into this complete-input classifier.

The degradation proxy forecasts a derived condition index using only five past
routines and all three sensor-score groups. It compares Ridge with persistence,
past linear trend and a training-mean control. Five-record windows cannot cross
large recording gaps or evaluation boundaries. This is a condition-index forecast,
not measured physical wear or RUL. The learned forecast has not beaten persistence
in the current tests, and selective diagnostic coverage is limited.

The separate replay lives in `system_embedded`, built with `platformio-system.ini`
from this research directory. It preserves the earlier replay and the live motor
firmware. The generated diagnostic and forecast C++ heads accept recorded features;
physical acquisition and raw DSP remain separate work.

Source: Moore and Sawyer, Sheffield dataset DOI
[10.15131/shef.data.27368490.v1](https://doi.org/10.15131/shef.data.27368490.v1),
CC BY 4.0. Publisher documentation and the initial full-data audit are retained in
`verification/dataset_review_20261025/`.
