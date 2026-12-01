# Edge-AI Based Robotic Actuator Fault Diagnosis and Degradation Prediction

The real KUKA dataset now has a separate [multisensor TinyML research pipeline](../research/kuka/README.md).
Its [diagnosis and degradation-proxy results](../research/kuka/artifacts/diagnosis_forecast/SYSTEM_RESULTS.md)
retain the original project topic and add explicit unknown states and causal forecasting.
Its experiments retain vibration, current and temperature and report event-phase
detection separately from the simulated-data accuracy below. It does not replace
the production model or validate physical remaining useful life.

The current default is the **healthy-baseline classifier**: 19 measured inputs,
95.875% validation accuracy and 92.5% held-out test accuracy on generated data.
It requires an explicitly verified healthy reference. The original 11-input model
is retained for comparison. See [MODEL_IMPROVEMENTS.md](MODEL_IMPROVEMENTS.md) for
current results, calibration, the project flow and reproduction instructions.

Implemented: synthetic sensor generation, dataset provenance, vibration filtering,
normalized FFT spectra, ten independent sensor features, adaptive sensor fusion,
processed feature dataset assembly, and grouped Random Forest evaluation.
Health scoring, configurable LOW/MEDIUM/HIGH risk, degradation trends, and Remaining
Useful Life estimation are also implemented, with stateful end-to-end Python inference.
The trained forest is exported to C++11 with verified host prediction parity.
An ESP32/Wokwi firmware demonstration now provides serial scenario selection,
on-device inference, LED risk indicators, a 20×4 status display, trend tracking,
and RUL estimation.
A Streamlit dashboard replays saved runs and presents synchronized diagnostics.
Requires Python 3.11 or later; this update was tested with Python 3.12.
Run commands from this directory.

For a complete code walkthrough, numerical ranges, review script, validation results,
limitations, and viva questions, see [`PROJECT_REVIEW_GUIDE.md`](PROJECT_REVIEW_GUIDE.md).

## Setup and use

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python -m simulation.generate_dataset --output data/raw/smoke --runs-per-condition 2 --cycles-per-run 12
python -m simulation.generate_dataset
python -m processing.build_dataset
python -m ml.train
python -m pipeline --archive data/raw/default/bearing_wear_000.npz --commission-simulation-start
python -m ml.export
streamlit run dashboard/app.py
```

The default command generates 48 runs of 100 cycles in `data/raw/default`.
Existing destinations require `--overwrite`; unrelated files cause a refusal even
with that flag. Use a separate output directory for each experiment. Do not run
concurrent writers against the same destination. Generation is staged before
publication, but file replacement is not a crash-atomic dataset transaction.
Use `--config path/to/system.yaml` or `--seed 123` to customize generation.
CLI overrides are included in the saved configuration.

## Architecture

- `config/system.yaml`: signal, processing, fusion, model, risk, and RUL parameters.
  `config.load_config()` validates strict keys, finite values, timing, bounds, and
  frequency limits. `config.validate_config()` validates modified configurations.
- `schema.py`: sole ordered class and feature definitions; the C++ exporter
  generates declarations from these definitions instead of manually copying them.
- `simulation/fault_models.py`: pure in-memory `generate_run(config, fault, run_id, seed)`
  returning a `SensorRun`. No file I/O except configuration validation.
- `simulation/generate_dataset.py`: storage and CLI; one compressed archive per run.
- `processing/filters.py`: causal vibration band-pass filtering, one window or batch.
- `processing/fft.py`: frequency bins, amplitude, and mean-square power spectra.
- `processing/features.py`: sensor feature matrix and causal temperature slopes.
- `processing/reliability.py`: quality estimates from raw sensor observations.
- `processing/fusion.py`: anomaly normalization, dynamic weights, and 11-column model rows.
- `processing/build_dataset.py`: processed archive/CSV assembly and validated loading.
- `ml/commissioning.py`: verified healthy references and 19-field classifier transformation.
- `ml/train.py`: fault-stratified grouped splits, compact forest fitting, and artifacts.
- `ml/evaluate.py`: accuracy, precision/recall/F1, confusion matrices, and importance.
- `ml/health.py`: classifier-independent health score and risk assessment.
- `ml/rul.py`: causal health-trend fitting and guarded RUL extrapolation.
- `pipeline.py`: stateful raw-sensor inference and strict JSON/CLI output.
- `ml/export.py`: C++11 forest generation, host compilation, and parity verification.
- `embedded/model.h`: generated classifier with schema-derived feature/class enums.
- `embedded/firmware_config.h`: generated deployment thresholds from model configuration.
- `embedded/firmware_logic.h`: fixed-memory health, risk, trend, and RUL runtime.
- `embedded/actuator_monitor.ino`: ESP32 serial demo, three risk LEDs, and status LCD.
- `tests/cpp/host_predict.cpp`: host-only parity driver, separate from future firmware.
- `platformio.ini`, `wokwi.toml`, `diagram.json`: ESP32 build and Wokwi circuit setup.
- `dashboard/data.py`: validated run discovery, causal replay, and chart preparation.
- `dashboard/app.py`: interactive Streamlit monitoring dashboard.
- `tests/`: deterministic simulation, configuration, spectral, corruption, and storage tests.

Feature extraction retains individual sensor measurements for later classification.
Fusion describes overall degradation without replacing the sensor feature vector.
The planned software increments are complete, including four-scenario integration
verification, ESP32 target compilation, and interactive Wokwi serial execution.

## Filtering and FFT

```python
import numpy as np
from config import load_config
from processing.filters import filter_vibration
from processing.fft import compute_spectrum

config = load_config()
with np.load("data/raw/smoke/imbalance_000.npz", allow_pickle=False) as run:
    filtered = filter_vibration(run["vibration"], config)
result = compute_spectrum(
    filtered, config["simulation"]["sample_rate_hz"],
    **config["processing"]["fft"],
)
print(result.frequency_hz.shape, result.amplitude.shape, result.power.shape)
```

The default filter is a causal Butterworth band-pass at 5–450 Hz. Prototype order
2 produces total order 4 (two biquads). Each snapshot starts with steady-state
delays scaled by its first sample; state never crosses the 60-second gaps.
Filtering preserves length and introduces phase delay and startup transients;
no samples are discarded. Current and temperature are not filtered here.
`design_vibration_filter(config)` exposes normalized SOS coefficients for eventual
embedded export. ESP32 coefficient/state/float32 parity is not yet verified.
Implementation follows SciPy's [Butterworth design](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.butter.html)
and [SOS filtering](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.sosfilt.html).

Both APIs accept `(samples,)` or `(windows, samples)` real numeric arrays with at
least four samples per window, return independent results, and reject NaN/infinity
or malformed inputs. One invalid sample rejects the whole supplied batch at these
low-level entry points; use `extract_and_fuse` to handle sensor dropouts. The filter accepts
arbitrary window lengths, using the sampling rate declared in configuration.

FFT defaults are mean removal followed by a periodic Hann window. `boxcar` is
also supported. No zero padding is used: 1,000 samples at 1,000 Hz yield 501 bins
with 1 Hz spacing. The one-sided [real FFT](https://numpy.org/doc/stable/reference/generated/numpy.fft.rfft.html)
includes DC and, for even lengths, Nyquist; these endpoints are not doubled.

- `amplitude`: input units, corrected by the window's coherent gain. Bin-centered
  sinusoid peaks recover their amplitude; off-bin tones spread across bins.
- `power`: input units squared per bin, normalized by `N * sum(window**2)` before
  one-sided doubling. Its sum equals the window-weighted mean square of the
  optionally demeaned input. This is not amplitude squared or power density per Hz.
- `frequency_hz` and `bin_width_hz`: the explicit frequency axis and spacing.

Feature extraction uses filtered, untapered samples for time-domain RMS/peak
features and `power` for spectral-band features. Hann-tapered RMS is not substituted
for time-domain RMS.

Old manifests without a `processing` configuration section remain replayable:
validation supplies the current processing defaults without changing the original
dictionary. Missing `processing.features` in second-increment manifests also gets
the current defaults. Explicitly provided filter, FFT, and feature sections must
be complete. New manifests save the full configuration. Record the effective processing configuration
with any derived data; original sensor archives are unchanged.

## Sensor feature extraction

```python
import numpy as np
from config import load_config
from processing.features import extract_features

config = load_config()
with np.load("data/raw/smoke/imbalance_000.npz", allow_pickle=False) as run:
    batch = extract_features(
        run["vibration"], run["current"], run["temperature"],
        run["elapsed_seconds"], config,
    )
print(batch.columns)
print(batch.values.shape)  # (12, 10) for the documented smoke dataset
print(batch.temperature_slope_available)  # False for the first cycle only
```

`extract_features` accepts raw vibration and current windows with matching shapes,
one temperature and timestamp per window, and the exact configured sample count.
It applies vibration filtering once, computes its FFT, and returns a `FeatureBatch`.
A single window also returns a two-dimensional `(1, 10)` feature matrix. Input arrays
are not modified. Current retains its DC component for both RMS and mean.

The column order comes from `schema.SENSOR_FEATURE_COLUMNS`, derived from the sole
canonical `FEATURE_COLUMNS`. This extractor returns only sensor features;
`fuse_features` appends the computed `fusion_score`.

| Feature | Definition / unit |
|---|---|
| `vib_rms` | Square root of mean squared filtered vibration; amplitude units |
| `vib_peak` | Maximum absolute filtered vibration; amplitude units |
| `crest_factor` | Peak divided by RMS; dimensionless |
| `dominant_frequency` | Largest-power FFT bin inside the configured filter passband; Hz |
| `low_band_energy` | Sum of FFT power for `lowcut <= f < band_split`; amplitude² |
| `high_band_energy` | Sum of FFT power for `band_split <= f <= highcut`; amplitude² |
| `current_rms` | Square root of mean squared raw current; A |
| `current_mean` | Mean raw current; A |
| `temperature` | Current cycle measurement; °C |
| `temperature_slope` | Temperature difference / actual elapsed seconds since preceding measurement; °C/s |

The default bands are `[5, 180)` and `[180, 450]` Hz. Their energies are mean-square
contributions, not time-integrated joules. The dominant bin uses power, excludes
DC/out-of-band bins, and selects the lower frequency for an exact tie. Frequencies
are not interpolated between bins. Windows with no FFT bins in either band fail
explicitly rather than returning misleading zeros. The configured vibration RMS
floor (default `1e-12`) makes crest factor and dominant frequency zero for negligible
vibration; RMS, peak, and energies keep their measured values. A zero-power spectrum
also yields zero dominant frequency.

Temperature slopes use earlier measurements only. The first measurement in a new
run has slope zero with `temperature_slope_available=False`; this flag distinguishes
missing history from observed flat temperature and is metadata outside the feature
matrix. Later slopes may be positive, flat, or negative and support irregular time
intervals. Times must be nonnegative and strictly increasing.

For streaming/chunked processing of the **same run**, pass both
`previous_temperature` and `previous_elapsed_seconds` for the measurement preceding
the chunk. This produces the same features as processing the full run. Reset history
by omitting both when starting a new run. Do not concatenate runs: the extractor
receives only sensor inputs and cannot infer run boundaries. Dataset assembly calls
it independently for each run and preserves run IDs alongside its outputs.

`vibration_features(filtered_vibration, config)` is the lower-level helper for
already-filtered samples. It returns the six vibration features as arrays with one
value per window; it does not apply the filter again. Both entry points reject
nonfinite sensor data. Labels, severity, and simulation metadata are never inputs.

## Adaptive sensor fusion

```python
import numpy as np
from config import load_config
from processing.fusion import extract_and_fuse

config = load_config()
with np.load("data/raw/smoke/bearing_wear_000.npz", allow_pickle=False) as run:
    fused, quality = extract_and_fuse(
        run["vibration"], run["current"], run["temperature"],
        run["elapsed_seconds"], config,
    )
print(fused.columns)                 # canonical 11-column FEATURE_COLUMNS
print(fused.values.shape)            # (12, 11)
print(fused.fusion_score)
print(fused.weights)                 # sensor name -> one weight per window
print(fused.classification_ready)    # gate future classifier input with this
```

For already-extracted inputs, use `fuse_features(feature_batch, reliability, config)`.
Supply a dictionary with exactly `vibration`, `current`, and `temperature`, each
containing a `[0, 1]` reliability array with one entry per row. Hardware diagnostic
reliabilities can use this interface without the simulation-oriented quality
heuristics. `extract_and_fuse` estimates reliability from observations automatically
and returns both the fused result and `SensorQuality` diagnostics.

Anomaly scores use `clip((value - normal) / (severe - normal), 0, 1)` with fixed
anchors in `fusion.anomaly_ranges`. Vibration takes the maximum of normalized RMS
and high-band energy; current uses RMS; temperature takes the maximum of normalized
absolute temperature and its positive rise rate. The slope term is omitted when
temperature history is unavailable. Falling temperature does not add slope anomaly.
The maximum keeps bearing broadband evidence from being averaged away by mild RMS.

For each sensor, `raw_weight = base_weight * reliability`; raw weights are divided
by their sum. The fusion score is the sum of `weight * anomaly`. Base weights are
0.50 vibration, 0.30 current, 0.20 temperature. All available scores are in `[0, 1]`.
With all reliabilities equal to one, weights exactly match their base values.
Reliability, anomalies, and weights remain available as separate outputs.

The anchors are explicit demonstration settings, not learned calibration or a
validated health scale. If they are fitted later, split by run ID first and fit only
on training runs; freeze and save them before validation/test evaluation. This stage
uses no labels, severity, corruption annotations, or statistics from the dataset
being processed. Realistic sensor overlap means healthy runs can have nonzero scores.

### Quality estimates and limitations

- Vibration: estimate broadband noise standard deviation using Hann FFT power in
  the configured quiet band, initially 80–160 Hz. This avoids the simulated shaft
  harmonics and bearing broadband starting at 180 Hz. It is distinct from the
  degradation high-band energy. A real actuator may need a different quality method.
- Current: estimate noise from the RMS second difference divided by `sqrt(6)`,
  suppressing DC and slow ripple under an independent white-noise assumption.
- Temperature: assess absolute change per elapsed second relative to a configurable
  plausible rate. The first sample or a sample after a dropout has range checks only;
  no rate estimate is claimed without history. The heuristic cannot detect every
  mild noise increase, slow bias, or stuck reading, and a real rapid temperature
  change may trigger it.

Within the configured noise/rate tolerance, reliability is one. Above it,
reliability is `(limit / estimate)**2`. Any nonfinite or out-of-range sample makes
the entire corresponding sensor window unusable with reliability zero. High
temperature or vibration alone is not grounds for a reliability penalty while it
remains inside the configured measurement range. These are explainable heuristics,
not probabilities of sensor correctness.

`quality.diagnostics` exposes noise estimates, absolute temperature rate, and rate
availability. Assessments are causal; passing both previous temperature and previous
timestamp supports chunked/streaming calls just as in feature extraction. A missing
previous temperature may be passed as NaN with its valid timestamp; it breaks rate
and slope history. Omit both when starting a new run.

### Missing data and classifier readiness

`extract_and_fuse` uses temporary zero placeholders only inside strict numerical
processing, then marks every feature of an unusable sensor as NaN before returning
it. Surviving sensor features retain their measured values. No substituted healthy
measurement is exposed to the classifier. A missing temperature invalidates the next
temperature slope; that next slope is zero with its history-availability flag false.

An unavailable sensor gets zero weight, and remaining positive weights renormalize.
If no sensor with positive base weight survives, weights are all zero, the fusion
score is NaN, and `fusion_available=False`. There is no invented healthy fallback.
`classification_ready` additionally requires all ten features to be finite and every
sensor to have positive reliability. Fractional positive reliability permits a
complete row; readiness is an input-completeness flag, not confidence in its diagnosis.
The first cycle can be ready with the documented zero/unavailable slope convention.

For complete rows, the first ten columns of `fused.values` are unchanged sensor
features and the final column is computed fusion. Incomplete rows must not be passed
to a classifier as-is. Any later imputation policy requires explicit training-only
fitting and separate validation. A partial-sensor fusion score can still be useful,
but downstream displays must retain sensor availability rather than presenting it
as a full-sensor assessment. Fusion itself does not perform classification or RUL.

Earlier manifests containing only `fusion.base_weights` get current anomaly and
reliability defaults through configuration validation without modifying the source.
Explicitly provided sections remain strictly validated. Save the effective config
with derived outputs to preserve the interpretation of scores.

## Processed feature datasets

```sh
# A small inspection dataset (raw smoke data must already exist):
python -m processing.build_dataset --source data/raw/smoke --output data/processed/smoke

# Full dataset: defaults to data/raw/default -> data/processed/default
python -m processing.build_dataset
```

The full default dataset has 48 runs × 100 cycles = 4,800 rows and 11 feature columns.
The smoke dataset has 8 runs × 12 cycles = 96 rows. Each destination contains:

- `features.npz`: numeric and Unicode arrays, loadable without pickle.
- `features.csv`: human-readable rows; missing numerical values are blank.
- `manifest.json`: canonical feature/sensor/class order, effective configuration,
  dependency versions, per-class counts, per-run row ranges, source seeds and hashes,
  a snapshot of the original raw manifest, and hashes for the NPZ and CSV outputs.

Rows follow raw-manifest run order and original within-run cycle order. Each run is
processed separately, so temperature history resets at every run boundary. Severity
zero rows keep their run's declared fault label: early fault ambiguity is retained.
All source rows remain present, including incomplete/all-dropout rows. No scaling,
imputation, calibration fitting, train/test assignment, or model training occurs.

The builder uses the source manifest's configuration, adding defaults only for
sections that did not exist in earlier increments. Editing today's default YAML
does not override processing settings already recorded in a source manifest.
The effective configuration and original manifest are both saved for traceability.
Source directories and files are read-only during processing.

```python
from processing.build_dataset import load_feature_dataset

dataset = load_feature_dataset("data/processed/default")
ready = dataset.arrays["classification_ready"]
X = dataset.X[ready]              # only canonical model features
y = dataset.y[ready]              # fault-name labels
groups = dataset.groups[ready]    # run IDs for the later grouped split
print(X.shape, len(set(groups)))
```

The loader returns every row. Select `classification_ready` explicitly before
classifier use. Keep the readiness counts when reporting evaluation coverage;
discarded incomplete rows must not silently improve reported results. Avoid taking
all numeric CSV columns as classifier inputs: severity, cycle, quality metadata,
and run identifiers are annotations, not members of `FEATURE_COLUMNS`.

| NPZ arrays | Shape / role |
|---|---|
| `X` | rows × 11, ordered by `FEATURE_COLUMNS` |
| `y`, `run_id` | rows, fault-name labels and group IDs |
| `cycle`, `elapsed_seconds`, `severity` | rows, original annotations |
| `classification_ready`, `fusion_available`, `temperature_slope_available` | rows, boolean flags |
| `anomaly_scores`, `reliability`, `weights`, `sensor_usable` | rows × 3, ordered by `SENSOR_NAMES` |
| `vibration_noise_estimate`, `current_noise_estimate_a`, `temperature_abs_rate_c_per_second` | rows, observation-quality diagnostics |

`load_feature_dataset` checks canonical ordering, NPZ checksum, array shapes/types,
finite classifier-ready rows, and agreement between row labels/groups and manifest
run boundaries. The CSV is an inspection export, not the loader's data source.
Per-run `row_start` is inclusive and `row_stop` is exclusive. The source path is
informational: processed loading does not require raw files to remain at that path.

Training splits **run IDs**, then selects their rows. It does not randomly mix windows
from one run across train/validation/test partitions. If combining separately generated
datasets later, namespace run IDs and check for duplicate runs before splitting.
Any fitted preprocessing must use training runs only.

Existing destinations require `--overwrite`. Source/output directory overlap,
unrelated output files, duplicate run IDs/archive references, unsafe source paths,
and malformed raw arrays are rejected. Generation completes before output publication;
the three output files are replaced individually with the manifest last. Publication
is not a crash-atomic transaction and concurrent writers are unsupported. A stale
manifest/archive combination is detected by the loader's checksum check.

## Random Forest training and evaluation

```sh
# Defaults: data/processed/default -> ml/artifacts/commissioned
python -m ml.train

# Explicit locations; existing output requires --overwrite
python -m ml.train --dataset data/processed/default --output ml/artifacts/experiment-01
```

The default split uses 8 training, 2 validation, and 2 test runs from each class:
32/8/8 runs, or 3,200/800/800 rows for the clean default dataset. Fault-stratified
run assignment is deterministic from `model.random_state`. The three run-ID sets are
disjoint and stored verbatim. The classifier uses only rows marked
`classification_ready`; coverage records total, ready, and excluded rows for every
partition. Every partition must retain at least one ready row from each class.

The forest follows the configured embedded-oriented starting point: 30 trees,
maximum depth 6, minimum leaf size 2, and seed 42. `n_jobs=1` removes parallel fit
ordering as a source of variation. No scaler, imputer, feature selection, class
resampling, hyperparameter search, or validation-driven tuning is applied. The
healthy-baseline model appends eight measured features to the canonical 11 raw
features; its saved preprocessing contract defines the 19-column order.
`--feature-mode raw` retains the original 11-column classifier.

The current generated artifacts under `ml/artifacts/commissioned/` contain:

- `model.joblib`: estimator plus feature/class order, effective configuration,
  dataset hash, and split run IDs.
- `training_manifest.json`: the same contract without executable model state, plus
  source dataset manifest, dependency versions, partition coverage, and model hash.
- `metrics.json`: validation and held-out test accuracy, per-class precision/recall/F1,
  macro/weighted averages, canonical confusion matrices, and predictions.
- `confusion_matrix_validation.csv` and `confusion_matrix_test.csv`: actual classes
  as rows and predicted classes as columns, both in canonical class order.
- `feature_importance.csv`: impurity-based forest importance in descending order.

Metrics are window-level and use each partition's ready rows only. They do not claim
run-level, industrial, or real-actuator performance. Feature importance is useful
for inspecting this forest, but correlated inputs share or redistribute importance;
it is not a causal measurement of sensor value.

For the retained original model in `ml/artifacts/default`, validation accuracy is `0.92125` and
held-out test accuracy is `0.74000`. The test confusion matrix exposes the gap:
one 100-window healthy run is predicted as misalignment, while misalignment also
loses windows to imbalance and healthy. This suggests sensitivity to run-level
variation. The result is deliberately retained rather than choosing a friendlier
split or tuning against the test set. Future improvements should use additional
independent runs and validation-only iteration, then evaluate the test partition
once under a newly versioned experiment. The implemented healthy-baseline experiment
now reaches 95.875% validation and 92.5% test accuracy on these same partitions;
see [MODEL_IMPROVEMENTS.md](MODEL_IMPROVEMENTS.md) for the separate fresh-run check.

`load_model_bundle("ml/artifacts/default")` verifies the manifest schema and model
checksum before loading. Joblib uses Python pickle semantics, so load model files
only from trusted project artifacts. The loader also checks that the bundle carries
the canonical features/classes and exact manifest split. It does not guarantee
compatibility across arbitrary scikit-learn versions; dependency versions are stored
for reproducibility. Later C/C++ export will translate and parity-test the forest
rather than loading Joblib on the ESP32.

## Health score and risk

Health remains independent of the Random Forest prediction. It is calculated only
from the adaptive fusion score:

```text
health_score = clip(100 * (1 - fusion_score), 0, 100)
```

Risk uses the configured boundaries without rounding: health `>= 70` is `LOW`,
health `>= 40` and `< 70` is `MEDIUM`, and health `< 40` is `HIGH`. Therefore exactly
70 is LOW and exactly 40 is MEDIUM. The output health score remains floating point;
round only when displaying it.

```python
from ml.health import assess_feature_matrix
from processing.build_dataset import load_feature_dataset

dataset = load_feature_dataset("data/processed/default")
assessment = assess_feature_matrix(dataset.X, dataset.manifest["config"])
print(assessment.health_score)
print(assessment.risk)
print(assessment.available)
```

`assess_health(fusion_score, config)` accepts a scalar or one-dimensional sequence.
`assess_feature_matrix(features, config)` accepts one canonical 11-feature row or a
batch and reads only the final `fusion_score` column. Both return one-dimensional
arrays through `HealthAssessment`, including for a scalar/one-row call. This stable
shape avoids separate scalar and batch branches in later pipeline code.

NaN fusion produces NaN health, `UNAVAILABLE` risk, and `available=False`. It does
not become a healthy, failed, or high-risk reading. Finite fusion overshoot is clipped
safely to health `[0, 100]`; infinite, complex, boolean, string, empty, or nested
score inputs are rejected. Direct `classify_risk` calls require finite health values
inside `[0, 100]`, while accepting NaN as unavailable.

Health can remain available when the fusion stage uses a subset of sensors. For that
reason, individual feature columns may be missing in `assess_feature_matrix` while a
valid fusion score remains. Displays must still show sensor availability and adaptive
weights; `assessment.available` means a fusion-based health score exists, not that
every sensor or the fault classifier is ready. Use the fusion batch's separate
`classification_ready` flag before Random Forest inference.

On the generated 4,800-row dataset, all fusion/health values are available. Healthy
runs remain LOW risk with health between about 82 and 100. At severity `>= 0.8`,
mean health is about 29 for bearing wear and imbalance and 38 for misalignment.
These figures reflect the fixed illustrative fusion anchors. They are not calibrated
failure probabilities, validated maintenance thresholds, or industrial safety limits.
The degradation/RUL stage consumes chronological health histories without changing
this per-cycle formula.

## Degradation trend and Remaining Useful Life

```python
from ml.rul import estimate_rul, estimate_rul_timeline

# One current estimate from chronological health history:
current = estimate_rul(cycles, health_scores, config)
print(current.trend, current.status, current.rul_cycles)

# A causal series for a dashboard chart:
timeline = estimate_rul_timeline(cycles, health_scores, config)
print(timeline.rul_cycles, timeline.available)
```

RUL is measured in operating cycles. The default estimator takes the latest 15
chronological entries and fits ordinary least squares to `cycle -> health_score`.
Missing historical health values inside that window are omitted, and at least 5 valid
samples are required. The cycle coordinates may have gaps; elapsed seconds are not
substituted. A fit is eligible for extrapolation only when health falls faster than
0.05 points per cycle and the fit has R² of at least 0.25. These settings live under
`rul` in the configuration.

For an eligible fit, the failure crossing and remaining life are:

```text
predicted_failure_cycle = cycle where fitted health reaches 20
rul_cycles = predicted_failure_cycle - current_cycle
```

Only a positive future projection is returned. `RULAssessment.available` is true for
`AVAILABLE` projections and `ALREADY_FAILED` results. When current health is at or
below the configured failure threshold, status is `ALREADY_FAILED`, trend is `FAILED`,
and RUL is exactly zero even when fewer than five samples exist. A negative or zero
projection while current health remains above threshold is rejected as
`FAILURE_PREDICTED_IN_PAST`; the predicted cycle and RUL stay NaN.

Unavailable results are explicit:

| Status | Meaning |
|---|---|
| `INSUFFICIENT_DATA` | Fewer than the configured valid samples in the recent window |
| `CURRENT_HEALTH_UNAVAILABLE` | Latest health is NaN; no stale estimate is reused |
| `FLAT_TREND` | Fitted slope lies within ±0.05 health points per cycle |
| `IMPROVING_TREND` | Health rises faster than the flat tolerance |
| `LOW_CONFIDENCE` | Health declines, but the linear fit fails the R² threshold |
| `FAILURE_PREDICTED_IN_PAST` | Extrapolated crossing is not after the current cycle |

Unavailable statuses carry NaN for `predicted_failure_cycle` and `rul_cycles`.
When enough points exist, flat/improving/low-confidence results retain slope and R²
for explanation. Insufficient and current-unavailable results do not invent fit
statistics. `samples_used` states how many valid health values entered the current
window. A current NaN takes precedence over older valid points.

`estimate_rul_timeline` evaluates every prefix of a run, so each output uses only its
current and earlier health values. Reset it for every actuator run; never concatenate
runs into one trend. It returns arrays for health, trend, slope, R², predicted failure
cycle, RUL, status, samples used, and availability. Trend labels are `DEGRADING`,
`FLAT`, `IMPROVING`, `FAILED`, or `UNAVAILABLE`.

Across the 48 generated runs at their final cycle, healthy runs produce no available
RUL (nine flat, two low-confidence, one improving). Of the 36 faulty runs, 21 have a
positive projection and 13 are already at/below the failure threshold; the remaining
two are guarded unavailable outcomes. This is expected for noisy short-window fits.
RUL is a demonstration extrapolation from the synthetic health score, not a calibrated
lifing model or industrial maintenance guarantee. The dashboard shows status,
slope/R², and availability alongside any numeric RUL.

## End-to-end Python inference

`ActuatorMonitor` joins the complete runtime path for one actuator:

```text
raw vibration/current/temperature
-> reliability -> filter/FFT/features -> adaptive fusion
-> Random Forest fault + probabilities
-> health/risk -> chronological trend/RUL
```

```python
from pipeline import ActuatorMonitor

# This loads Joblib, so use only a trusted project model artifact.
monitor = ActuatorMonitor.from_artifact("ml/artifacts/default")
results = monitor.process_archive("data/raw/default/bearing_wear_000.npz")
latest = results[-1]
print(latest.predicted_fault, latest.health_score, latest.risk)
print(latest.rul.status, latest.rul.rul_cycles)
```

Each monitor owns state for exactly one chronological actuator run. `process(...)`
accepts one raw vibration window, one matching current window, scalar temperature,
cycle, and elapsed timestamp. Cycle and time must both increase. It carries the prior
temperature/timestamp for slope reliability and keeps cycle/health history for RUL.
Processing failures do not commit state. Call `reset(clear_baseline=True)` before
switching actuators, then supply the new verified healthy reference. `reset()`
preserves the reference for a new history of the same actuator. `process_run(...)` resets by default; pass `reset=False` only to append a later
chunk from the same run. The class is not thread-safe, so use a separate instance per
actuator and serialize calls to each instance.

The model bundle's saved configuration is the runtime source of truth. Current
defaults are added only for configuration sections introduced after that artifact
was trained. Runtime feature order and fault labels must match the canonical schema,
and the fitted estimator must accept its declared 11- or 19-feature schema. The
19-feature model additionally requires a verified healthy baseline before prediction.

When all required sensors and the model's healthy baseline are available, the result contains a canonical fault label and
probabilities in `FAULT_LABELS` order. If any sensor feature group is unusable,
prediction is `UNAVAILABLE`, probabilities are empty, and the model is not called.
Partial-sensor fusion may still provide health/risk, with quality, usability,
reliability, anomaly, and dynamic-weight outputs retained. When all sensors are
unavailable, fault, fusion, health, risk, trend, and RUL expose their documented
unavailable states.

`InferenceResult.feature_values` stays in `FEATURE_COLUMNS` order and `features`
provides the equivalent name/value mapping. `to_dict()` produces strict JSON data:
unavailable NaN values become `null`, NumPy values become native Python types, and
all availability/status fields remain explicit. It does not include the synthetic
ground-truth fault or severity.

The CLI prints the final cycle as JSON by default or writes every cycle to a file:

```sh
python -m pipeline \
  --model ml/artifacts/default \
  --archive data/raw/default/imbalance_000.npz

python -m pipeline \
  --archive data/raw/default/bearing_wear_000.npz \
  --output data/processed/inference/bearing_wear_000.json
```

Existing JSON outputs require `--overwrite`; directories and symlinks are rejected.
File output is staged and replaced atomically. Archive replay requires the five raw
arrays `vibration`, `current`, `temperature`, `cycle`, and `elapsed_seconds` and uses
`numpy.load(..., allow_pickle=False)`.

As a smoke check, the final cycle of run `000` for each condition is classifier-ready
and predicts the matching fault. Final health/risk values are approximately 96.8/LOW
for healthy, 36.7/HIGH for bearing wear, 26.9/HIGH for imbalance, and 47.3/MEDIUM for
misalignment. Bearing wear's final declining trend is low confidence, while imbalance
and misalignment return positive RUL projections. This single-run check supplements
the grouped evaluation; it does not replace the final multi-scenario integration suite.

## C++ model export and parity

After generating the default processed dataset and training the model, run:

```sh
python -m ml.export
# Regenerate existing export files explicitly:
python -m ml.export --overwrite
# Targeted export tests:
python -m pytest tests/test_export.py -q
```

A C++11 host compiler named `c++` is required; select another using `--compiler`.
No additional Python export package is needed. The CLI accepts `--model`,
`--dataset`, and `--output` directories. The parity dataset must match the training
artifact's recorded dataset hash. Only load trusted model artifacts, since their
Joblib deserialization can execute code.

The exporter writes `embedded/model.h`, `firmware_config.h`, `export_manifest.json`,
and `parity_report.json` after compilation and verification succeed. Existing named
export files require `--overwrite`; unrelated firmware files are preserved.
Files are staged and individually replaced, not published as a crash-atomic group.
The manifest records model, dataset, and header hashes, effective configuration,
schema ordering, training versions, compiler, and host table layout.

The current header accepts 19 finite `float` classifier values. Fill the first 11
raw measurements in `FEATURE_COLUMNS` order, then call
`append_baseline_features(features, healthy_baseline)` before prediction. The
helper requires a verified healthy reference with 11 raw values; a raw-model export
retains the original 11-input contract.

```cpp
#include "model.h"

// Fill all entries from the sensor processing/fusion pipeline before inference.
int classify(const float* features, std::size_t count) {
    return actuator_model::predict(features, count);
}
```

The returned index uses canonical `FAULT_LABELS` order; `kFaultLabels[index]`
provides the name. Null input, wrong feature count, NaN, or infinity returns
`kUnavailable` (-1); check this before indexing labels. For probabilities, call
`predict_proba(features, count, probabilities)` with storage for `kClassCount`
doubles. It returns false for invalid input and fills outputs with NaNs; a null
output pointer also returns false. Generated enums and `kFeatureNames` expose the
shared schema. Include the header in one inference translation unit to avoid
duplicating its static tables across object files.

Inputs use float32, while thresholds, leaf probabilities, and sequential probability
accumulation retain double64 precision. This preserves the trained forest's
[mean-of-tree-probabilities prediction](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html).
The exporter maps the estimator's alphabetical class order to the canonical order,
while preserving its original tie-breaking behavior. Compile without fast-math or
floating-point contraction, as in the supplied host driver. The classifier uses
static tables and fixed stack arrays with no heap allocation.

The current 30-tree model contains 1,438 nodes and 734 leaves. Host table storage is
46,572 bytes (45.5 KiB), excluding label strings, executable code, and runtime
buffers. This is not an ESP32 flash/RAM measurement or latency benchmark.

Verified parity covers all 4,800 classifier-ready dataset rows, 1,000 seeded random
feature vectors, and 2,112 vectors at/around all 704 split thresholds. All 7,912
vectors matched Python classes, probabilities (observed maximum error zero), and
individual tree paths. Three nonfinite vectors were rejected. Tests additionally
exercise probability averaging, tied predictions, malformed API arguments,
repeatable headers, provenance checks, and overwrite protection.

Classifier export verifies inference on identical float32 feature vectors. ESP32
target timing and raw-sensor DSP parity have not been measured; no target-device or
diagnostic-performance claim is made.

## ESP32 and Wokwi demonstration

The Wokwi firmware replays 100 deterministic feature cycles for each condition and
runs the exported Random Forest directly. The playback endpoints come from seeded
synthetic run `000`; values between them are linearly interpolated to keep the demo
small and deterministic. `scenario` in serial output is demonstration ground truth
and never enters the classifier. Early fault cycles may therefore still predict as
healthy, which is expected when degradation has barely begun.

Install PlatformIO separately, then build from the project root:

```sh
pio run
pio device monitor --baud 115200
```

The included `wokwi.toml` points to PlatformIO's ESP32 build output. Open the project
root with the Wokwi extension after `pio run`, start the simulation, and use the
Serial Monitor. The firmware begins healthy playback automatically at four simulated
cycles per second. This acceleration affects wall-clock presentation only: reported
cycle numbers and elapsed time retain the configured 60-second interval.

Serial commands are single characters:

| Command | Action |
|---|---|
| `0` | Reset and select healthy |
| `1` | Reset and select bearing wear |
| `2` | Reset and select imbalance |
| `3` | Reset and select misalignment |
| `m` | Toggle manual sensor mode |
| `c` | Capture verified healthy manual controls as the classifier reference |
| `n` | Pause automatic playback and advance one cycle |
| `a` | Toggle automatic playback |
| `r` | Restart the selected scenario |
| `h` or `?` | Print help |

### Using the virtual sensors

The circuit includes three knob potentiometers below the ESP32. Click and drag a
knob, or click it and use Left/Right, Page Up/Page Down, Home, and End. Their
assignments and firmware mappings are:

| Wokwi control | ESP32 ADC | Firmware value |
|---|---:|---:|
| `VIBRATION` | GPIO 32 | normalized vibration level, 0.0–1.0 |
| `CURRENT` | GPIO 33 | motor current, 0.8–2.2 A |
| `TEMPERATURE` | GPIO 34 | temperature, 20–80 °C |

Build with `pio run`, fully stop and restart Wokwi so it loads the updated circuit,
then type `m` in the Wokwi Terminal. `MANUAL SENSOR MODE ON` confirms the mode. Turn
the controls to a verified healthy state and press `c`; classification waits for
this reference. Then adjust the controls while playback advances, or type `n` for one controlled sample at a
time. Type `a` to pause/resume and `m` again to return to automatic scenario mode.
Commands `0`–`3` remain available in manual mode; there they select the deterministic
spectral template used for dominant frequency, crest factor, and relative frequency
band energy. They do not replace the three live control values.
Changing the selected scenario or mode clears the manual reference, requiring a
new verified healthy commissioning step.

The manual adapter is an embedded UI/inference demonstration. A potentiometer is not
a vibration transducer and does not create a 1 kHz waveform or a measured FFT. The
adapter maps vibration level into representative RMS/peak values, scales the selected
scenario's fixed spectral pattern, maps current into mean/RMS values, calculates
temperature slope from consecutive readings using the 60-second logical interval,
and recomputes fusion from the documented sensor weights and anomaly anchors. It
passes the unchanged canonical 11-feature vector to the unchanged exported Random
Forest. See the [Wokwi potentiometer reference](https://docs.wokwi.com/parts/wokwi-potentiometer)
for simulator control details.

Each cycle emits one JSON object with mode, scenario, cycle/time, vibration input,
current, temperature, predicted fault, canonical class probabilities, fusion score,
health, risk, trend, RUL status/value, slope, and fit quality. Green, yellow, and red
LEDs on GPIO 25, 26, and 27 show LOW, MEDIUM, and
HIGH risk. The 20×4 I²C LCD on GPIO 21 (SDA) and GPIO 22 (SCL) shows scenario/cycle,
predicted fault, health/risk, and RUL. When no estimate is defensible, its last row
shows the reason, such as `RUL:NEED HISTORY`, `RUL:FLAT TREND`, or
`RUL:LOW CONFIDENCE`. RUL remains unavailable until enough health history exists and
the trend passes the configured direction and confidence checks.

`firmware_config.h` is regenerated from the validated saved model configuration, so
cycle timing, risk thresholds, and RUL settings do not drift from Python. The firmware
uses fixed arrays: 15 health-history entries plus model inference buffers, with no
heap allocation in its monitoring logic. Real sensor integration should replace the
demonstration adapter with a producer that fills all 11 canonical entries after
filtering, FFT, feature extraction, reliability assessment, and fusion.

Host tests compile both the portable firmware core and the Arduino sketch surface.
Across 400 playback cycles, C++ matches Python for class probabilities, health/risk,
trend, and RUL. The current PlatformIO ESP32 build uses 22,280 bytes RAM (6.8%) and
347,757 bytes flash (26.5%); interactive Wokwi execution previously produced serial scenario
outputs. These are functional checks rather than target latency measurements.

## Streamlit dashboard

Install the declared dependencies and launch the dashboard from the project root:

```sh
python -m pip install -r requirements.txt
streamlit run dashboard/app.py
```

Use the sidebar to select `default` or `smoke`, choose the healthy-baseline or
original comparison model, filter by condition, choose a run,
and move to any cycle. The selected cycle controls all displays. Four primary metrics
show predicted fault, health, risk, and RUL. Supporting panels show canonical fault
probabilities, adaptive fusion weights through the selected cycle, the causal health
history and failure threshold, raw/filtered vibration waveforms, and the filtered FFT
amplitude spectrum. The details panel includes current, temperature, fusion score,
sensor reliability/usability, and all canonical model features.

The dashboard reads only generated raw archives and the trusted local model artifact,
then replays `ActuatorMonitor`. The explicit simulator commissioning option checks
that the first window has zero severity and uses its measured features as the
reference. Fault and severity are not classifier inputs. Those annotations appear separately so early or
overlapping-window disagreements remain visible. Histories stop at the selected cycle,
and unavailable classification, health, or RUL states remain explicit instead of being
replaced by a guessed value. A vibration dropout produces an unavailable waveform and
spectrum while the pipeline can still display any valid partial-sensor health result.

Run discovery accepts only the generated manifest format, canonical fault labels,
unique run IDs, and regular `.npz` files located directly inside the selected dataset
directory. Streamlit caches each completed run replay, so moving the cycle slider does
not rerun inference. Cache keys include archive, model, manifest, and configuration
file modification times and sizes so replaced inputs trigger a new replay. The first
load processes every cycle of the selected run (100 for the default dataset).

The app and data preparation have automated coverage for manifest validation, unsafe
paths, replay shapes, selected-cycle FFT data, causal history limits, dropout display,
and a real Streamlit render. As elsewhere in this project, its outputs are illustrative
synthetic diagnostics rather than a maintenance recommendation.

## Final integration verification

From the project root, run:

```sh
python -m pytest -q
python -m verification.integration
# Save or refresh the checked report explicitly:
python -m verification.integration --output verification/integration_report.json --overwrite
```

The report records input hashes and checks each condition's complete run `000`
(400 raw windows total), matching runtime features against stored processing output,
compiling the saved C++ model, and comparing all predictions, probabilities, and tree
paths. It also checks strict JSON output, run reset, partial/total dropout and recovery,
and disjoint training/validation/test run IDs. Dashboard interaction tests switch among
all four conditions and between initial and final cycles. A separate test changes
ground-truth annotations while proving the inference outputs stay identical.

The checked report is `verification/integration_report.json`. Final-cycle results are:

| Run | Prediction | Health | Risk | RUL (cycles) |
|---|---|---:|---|---|
| healthy_000 | healthy | 96.8 | LOW | Unavailable: flat trend |
| bearing_wear_000 | bearing_wear | 36.7 | HIGH | Unavailable: low confidence |
| imbalance_000 | imbalance | 26.8 | HIGH | 26.8 |
| misalignment_000 | misalignment | 47.2 | MEDIUM | 38.5 |

All 400 vectors have zero C++ class/path mismatches and zero observed probability
error. These selected runs establish end-to-end consistency, not unseen-run accuracy.
Re-evaluation of the saved commissioned model gives 95.875% validation accuracy and
92.5% test accuracy (800 windows and eight runs in each partition); no model was retrained
or tuned during integration verification.

The automated suite also covers the separate 400-cycle firmware feature-playback
demo and its host Arduino API compile check. ESP32 compilation and interactive Wokwi
serial execution were checked for the original demonstration. The updated firmware
compiles successfully for ESP32; this update was not flashed or interactively run
in Wokwi. Target timing was not measured. The firmware
demonstrates feature input; raw-sensor DSP remains implemented in Python.

## Timing, units, and assumptions

Each cycle starts a 1-second vibration/current window sampled at 1,000 Hz. Window
starts are 60 seconds apart; samples are not continuous across cycles. Cycle indices
start at zero. Temperature is measured at the window start, evolving toward the
previous cycle's thermal target during the preceding 60-second interval. The initial
thermal state is healthy steady state. Future temperature slopes can use elapsed
seconds, while RUL will use cycles.

Vibration is in arbitrary amplitude units, current in amperes, and temperature in
degrees Celsius. Current is a positive DC-like motor-current signal with shaft-rate
ripple, not a modeled AC supply waveform. Shaft speed is nominally 30 Hz and varies
per run; load and ambient temperature are constant within each run. Bearing signals
use Gaussian broadband noise above 180 Hz and random damped 320 Hz impacts. An FFT
is used internally to synthesize broadband noise, not as a production feature stage.

These are illustrative, uncalibrated physical simplifications, not exact bearing
physics or evidence of industrial diagnostic accuracy. Fault severity progresses
from 0 to 1; healthy severity stays zero. Fault type describes the run's developing
fault even when severity is zero. With the same seed, initial sensor windows are
identical across labels. Load/noise distributions overlap, so labels should not be
inferred from a single deterministic threshold.

## Dataset contract

Each NPZ can be read using `numpy.load(path, allow_pickle=False)`:

| Array | Shape | Meaning |
|---|---|---|
| vibration, current | cycles × samples | Raw sensor windows |
| temperature | cycles | Temperature measurements |
| cycle, elapsed_seconds | cycles | Cycle indices and window start times |
| severity | cycles | Ground-truth progression, never a model input |

`manifest.json` stores format version, effective configuration, units, run IDs,
relative archive paths, class labels, independent per-run seeds, latent run
parameters, and corruption annotations. All archives contain numeric arrays only.
Seeds reproduce numerical arrays with the same dependency versions; cross-version
bitwise reproducibility is not guaranteed. Keep the environment versions alongside
experiment results when sharing datasets.

Labels, severity, latent parameters, and corruption annotations are ground truth,
not classifier features. Later training must split by run ID before fitting any
normalization or model, keeping all windows of a run in the same partition.

Noise and dropout injection are off by default. Their probabilities apply
independently per sensor per cycle. Extra noise has a configurable multiplier;
dropout replaces an entire sensor window (or temperature sample) with NaNs. If both
occur, dropout wins. Metadata lists affected zero-based cycles separately for each
sensor. Disabling corruption reproduces the same underlying signals. Later
reliability processing estimates quality from observations without reading
these annotations. `extract_and_fuse` handles NaNs at the sensor-window level.
