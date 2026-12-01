# Model improvements and current flow

The default classifier now compares measured features with an explicitly verified
healthy reference for the same actuator. This reduces the effect of differences in
normal vibration, load and current between runs. The original model remains available
under `ml/artifacts/default`; the new model is under `ml/artifacts/commissioned`.

## Measured results

| Evaluation | Original model | Calibrated model | Samples |
|---|---:|---:|---|
| Validation | 92.125% | 95.875% | 8 runs, 800 windows |
| Held-out test | 74.000% | 92.500% | 8 runs, 800 windows |
| Additional simulator runs | 85.375% | 91.6875% | 16 runs, 1,600 windows |

The original 32/8/8 training/validation/test run assignments and forest settings
(30 trees, depth 6, minimum leaf size 2) are unchanged. Whole runs remain disjoint.
The extra evaluation loads the saved models, generates new runs with seed
`20261011`, and performs no fitting or model selection. Reports are saved in
`ml/artifacts/commissioned/metrics.json`, `verification/integration_report.json`
and `verification/generalization_report.json`.

These are window-level results from the same simulator, not accuracy on physical
actuators. The change was evaluated after the original test results were known;
the additional simulator evaluation helps check the improvement, but an external
dataset and real hardware validation are still needed.

## What changed

The existing 11 raw features remain the signal-processing and health contract.
The classifier receives those 11 features plus eight measured additions:

- Six changes relative to the healthy reference: vibration RMS, vibration peak,
  low-band energy, high-band energy, current RMS and mean current. Each is
  `current_value / healthy_value - 1`.
- Temperature change from the healthy reference.
- High-band energy divided by total low- and high-band energy.

There are 19 classifier inputs in a saved, explicit order. Cycle identifiers,
fault annotations and severity are excluded. Training, Python replay, the dashboard
and generated C++ use the same transformation. Missing sensor readings make
classification unavailable; the monitor can still report health from usable sensors.
Health and RUL remain separate from classifier certainty.

## Project flow

```mermaid
flowchart TD
    A[Verified healthy sensor windows] --> B[Stored healthy reference]
    C[New vibration, current and temperature window] --> D[Sensor quality checks]
    D --> E[Causal filtering, FFT and 10 sensor features]
    E --> F[Adaptive fusion and 11 raw features]
    F --> G[Append 8 relative and spectral features]
    B --> G
    G --> H[Random Forest: fault type and scores]
    F --> I[Health, risk and chronological trend]
    I --> J[Guarded RUL extrapolation]
    H --> K[Dashboard or ESP32 display]
    J --> K
```

The healthy reference must be established before fault classification. The simulator
explicitly starts each run at zero severity; that assumption is checked when using
its commissioning option. Real hardware must be verified healthy by the operator;
an arbitrary first observation is never automatically treated as healthy.

## Use the improved version

Run from `edge-ai-actuator` with its environment activated:

```sh
streamlit run dashboard/app.py
```

Select **Healthy-baseline model** in the sidebar and leave **Use simulator's known healthy
start** enabled for generated data. Select **Original comparison model** to compare outputs.
If commissioning is disabled, the calibrated model explicitly reports that its
healthy baseline is missing.

To replay a generated run from the command line:

```sh
python -m pipeline --archive data/raw/default/bearing_wear_000.npz --commission-simulation-start
```

For a physical actuator, supply verified healthy raw-feature values using
`--healthy-baseline healthy_baseline.json`. The file is an object with all 11 names
from `schema.FEATURE_COLUMNS` and finite numeric values. Several verified healthy
windows can be averaged through the Python API:

```python
from pipeline import ActuatorMonitor

monitor = ActuatorMonitor.from_artifact("ml/artifacts/commissioned")
# Rows must come only from verified healthy windows of this actuator.
monitor.set_healthy_baseline(verified_healthy_raw_feature_rows)
result = monitor.process(vibration_window, current_window, temperature, cycle, elapsed_seconds)
```

`monitor.commission(vibration, current, temperature)` captures one complete verified
healthy window without advancing the monitor history. `reset()` preserves its
reference for the same actuator; use `reset(clear_baseline=True)` when changing
actuators, then commission the replacement. Never update the reference automatically
as degradation develops.

## Reproduce and verify

```sh
python -m ml.train --overwrite
python -m ml.export --overwrite
python -m pytest -q
python -m verification.integration --output verification/integration_report.json --overwrite
python -m verification.generalization --output verification/generalization_report.json --overwrite
```

The training CLI defaults to the commissioned model. To run a separate original
feature experiment, use `--feature-mode raw --output ml/artifacts/raw-experiment`.
The Python training API retains its original raw mode unless `commissioned=True`.
The saved model library version is pinned in `requirements.txt`; retrain and export
together when changing that dependency.

Verification completed: 292 main-project tests; all four conditions and sensor
dropout/recovery in integration; 7,912 C++ parity vectors with zero class or tree-path
mismatches and zero observed probability error; successful ESP32 target compilation.
The generated forest has 30 trees, 1,438 nodes and 46,572 bytes of model tables.
The ESP32 build uses 22,328 bytes of RAM and 347,737 bytes of flash.

Automatic firmware playback uses the scenario's known healthy reference. In manual
mode (`m`), set verified healthy controls and press `c` to capture the reference;
classification waits until this is done. Changing mode or scenario clears the
manual reference. Firmware remains an engineered-feature demonstration: physical
sensor acquisition and Python-to-ESP32 raw-signal DSP parity were not added here.
This update was compiled, but it was not flashed or interactively tested in Wokwi.

## Archived comparison and the next improvement

The alternative implementation has corrected FFT processing, independent causal
cycle filtering, a consistent 14-feature model schema, held-out mechanical evaluation
and training-only UR3 imputation. It was moved out of the active workspace to the Mac
Trash during cleanup on 21 October 2026. Its recovery location is recorded in
`verification/workspace_cleanup_20261021.json`; it is not required by this project.
UR3 protective-stop/grip labels remain a separate event task; combining their
predictions with bearing-fault classes would require aligned data and labels.

The next useful investment is labeled physical-actuator runs covering different
speeds, loads, temperatures and fault stages. Collect healthy reference windows for
each actuator and split evaluation by actuator and complete run. Measure per-class
recall and false alarms, particularly during early faults. Real run-to-failure
histories are needed before RUL estimates can support maintenance decisions.
The current held-out model's weakest class is misalignment: 167 of 200 windows
are correct (83.5% recall), with 28 mistaken for imbalance. Prioritize examples
that distinguish those two faults under different loads and speeds.
