# KUKA multisensor TinyML research pilot

This is an experiment on recorded robot event phases, not a validated mechanical root-cause or lifetime predictor.
The production simulated-data model and live motor firmware are unchanged.

## Data and fixed protocol

- 395 fingerprints, each containing six related motion segments.
- Healthy 25.6 kHz reference data span 24 recording days.
- Healthy train/calibration/test fingerprints: 134/63/55.
- Event train/calibration/test fingerprints: 20/9/114.
- Normal detectors fit only healthy training records. Random Forest additionally uses the predefined June event training block.
- All thresholds use the same healthy calibration false-alarm target. Event calibration labels are reserved and do not choose thresholds.
- All motions and bandwidth variants of each fingerprint share its partition; recording days are disjoint.
- Vibration, current and temperature are retained. The joint-6 current trigger is excluded.
- Native data are filtered before resampling. The 100 Hz variant reduces both acceleration and current bandwidth.
- These are whole-motion features available after the recorded motion; they do not validate one-second online decisions.
- Frozen protocol SHA-256: `18f0c2430a7b357dc37648f46ac54483ae3102cda1628cfb2b5321264cc86f0f`.

## Main findings and counterexamples

- At 100 Hz on the matched-source test, fixed fusion raises 2 false alarms and conditioned fusion raises 1 among only 5 healthy fingerprints. Both detect all 114 event fingerprints.
- Across the full 100 Hz test, the direction reverses: fixed fusion raises 2 false alarms and conditioned fusion raises 6 among 55 healthy fingerprints. The proposed correction therefore does not show a consistent improvement.
- Temperature alone attains 100.0% event-phase classification accuracy here. This is a strong warning about temperature/recording-period separation; it does not prove mechanical diagnosis.
- With unflagged synthetic vibration-feature noise, reliable fusion's healthy false-alarm fraction is 100.0%. The availability gate cannot identify arbitrary noisy-but-finite sensors.
- Under a flagged single-modality loss, the reliable detector can continue producing scores. Coverage is distinct from correct decisions; the full false-alarm and recall results remain relevant.
- This pilot establishes a reproducible implementation and exposes limitations. It does not yet establish a journal-level method improvement.

## Results on matched acquisition rates

The primary table includes only 25.6 kHz source recordings. This removes the direct low/high sampling-rate label shortcut, but temperature, calendar and single-robot trajectory confounds remain.
The test class proportions are uneven. Accuracy and PR-AUC must be interpreted with prevalence, class recall, false alarms and the small healthy denominator.

### Resampled acceleration: 10240 Hz

Held-out matched-source test: 5 healthy-phase and 114 event-phase fingerprints.

| Method | Macro F1 | Balanced accuracy | Event recall | Healthy false alarms | Coverage |
|---|---:|---:|---:|---:|---:|
| global_fusion | 94.2% | 90.0% | 100.0% | 20.0% | 100.0% |
| vibration | 94.2% | 90.0% | 100.0% | 20.0% | 100.0% |
| current | 100.0% | 100.0% | 100.0% | 0.0% | 100.0% |
| temperature | 100.0% | 100.0% | 100.0% | 0.0% | 100.0% |
| fixed_fusion | 94.2% | 90.0% | 100.0% | 20.0% | 100.0% |
| conditioned_fusion | 94.2% | 90.0% | 100.0% | 20.0% | 100.0% |
| conditioned_reliable_fusion | 94.2% | 90.0% | 100.0% | 20.0% | 100.0% |
| conditioned_reliable_without_control_xy | 87.1% | 80.0% | 100.0% | 40.0% | 100.0% |
| isolation_forest | 87.1% | 80.0% | 100.0% | 40.0% | 100.0% |
| random_forest | 94.2% | 90.0% | 100.0% | 20.0% | 100.0% |

Proposed fusion macro-F1 day-block bootstrap 95% interval: 77.9%–100.0%. This interval is conditional on the supplied single-robot subset.

Temperature context outside three healthy-training standard deviations: 114 test fingerprints.

### Resampled acceleration: 3200 Hz

Held-out matched-source test: 5 healthy-phase and 114 event-phase fingerprints.

| Method | Macro F1 | Balanced accuracy | Event recall | Healthy false alarms | Coverage |
|---|---:|---:|---:|---:|---:|
| global_fusion | 94.2% | 90.0% | 100.0% | 20.0% | 100.0% |
| vibration | 94.2% | 90.0% | 100.0% | 20.0% | 100.0% |
| current | 100.0% | 100.0% | 100.0% | 0.0% | 100.0% |
| temperature | 100.0% | 100.0% | 100.0% | 0.0% | 100.0% |
| fixed_fusion | 94.2% | 90.0% | 100.0% | 20.0% | 100.0% |
| conditioned_fusion | 94.2% | 90.0% | 100.0% | 20.0% | 100.0% |
| conditioned_reliable_fusion | 94.2% | 90.0% | 100.0% | 20.0% | 100.0% |
| conditioned_reliable_without_control_xy | 94.2% | 90.0% | 100.0% | 20.0% | 100.0% |
| isolation_forest | 87.1% | 80.0% | 100.0% | 40.0% | 100.0% |
| random_forest | 100.0% | 100.0% | 100.0% | 0.0% | 100.0% |

Proposed fusion macro-F1 day-block bootstrap 95% interval: 77.9%–100.0%. This interval is conditional on the supplied single-robot subset.

Temperature context outside three healthy-training standard deviations: 114 test fingerprints.

### Resampled acceleration: 100 Hz

Held-out matched-source test: 5 healthy-phase and 114 event-phase fingerprints.

| Method | Macro F1 | Balanced accuracy | Event recall | Healthy false alarms | Coverage |
|---|---:|---:|---:|---:|---:|
| global_fusion | 94.2% | 90.0% | 100.0% | 20.0% | 100.0% |
| vibration | 87.1% | 80.0% | 100.0% | 40.0% | 100.0% |
| current | 100.0% | 100.0% | 100.0% | 0.0% | 100.0% |
| temperature | 100.0% | 100.0% | 100.0% | 0.0% | 100.0% |
| fixed_fusion | 87.1% | 80.0% | 100.0% | 40.0% | 100.0% |
| conditioned_fusion | 94.2% | 90.0% | 100.0% | 20.0% | 100.0% |
| conditioned_reliable_fusion | 94.2% | 90.0% | 100.0% | 20.0% | 100.0% |
| conditioned_reliable_without_control_xy | 100.0% | 100.0% | 100.0% | 0.0% | 100.0% |
| isolation_forest | 87.1% | 80.0% | 100.0% | 40.0% | 100.0% |
| random_forest | 94.2% | 90.0% | 100.0% | 20.0% | 100.0% |

Proposed fusion macro-F1 day-block bootstrap 95% interval: 77.9%–100.0%. This interval is conditional on the supplied single-robot subset.

Temperature context outside three healthy-training standard deviations: 114 test fingerprints.

## Wider 100 Hz test

This supplementary test includes both source sampling rates: 55 healthy and 114 event-phase fingerprints. The larger healthy denominator exposes a reversal in the proposed correction benefit.

| Method | Macro F1 | Event recall | Healthy false alarms | Coverage |
|---|---:|---:|---:|---:|
| global_fusion | 96.5% | 100.0% | 9.1% | 100.0% |
| vibration | 97.9% | 100.0% | 5.5% | 100.0% |
| current | 98.6% | 100.0% | 3.6% | 100.0% |
| temperature | 100.0% | 100.0% | 0.0% | 100.0% |
| fixed_fusion | 98.6% | 100.0% | 3.6% | 100.0% |
| conditioned_fusion | 95.8% | 100.0% | 10.9% | 100.0% |
| conditioned_reliable_fusion | 95.8% | 100.0% | 10.9% | 100.0% |
| conditioned_reliable_without_control_xy | 95.1% | 100.0% | 12.7% | 100.0% |
| isolation_forest | 97.9% | 100.0% | 5.5% | 100.0% |
| random_forest | 96.5% | 100.0% | 9.1% | 100.0% |

## Sensor loss and unflagged feature noise

The following compares complete-input fusion with the detector that renormalizes weights across usable sensors. At least two usable sensor modalities are required in every motion. Unavailable results are not counted as healthy predictions.
Perturbations are applied to extracted feature groups with explicit validity flags. They are not raw hardware fault experiments. Unflagged noise perturbs vibration features by three training IQR scales without changing validity flags.

| Rate | Perturbation | Fixed fusion coverage | Reliable fusion coverage | Reliable fusion event recall | Reliable fusion healthy false alarms |
|---|---|---:|---:|---:|---:|
| 10240 | missing_vibration | 0.0% | 100.0% | 100.0% | 0.0% |
| 10240 | missing_current | 0.0% | 100.0% | 100.0% | 5.5% |
| 10240 | missing_temperature | 0.0% | 100.0% | 100.0% | 1.8% |
| 10240 | unflagged_vibration_feature_noise | 100.0% | 100.0% | 100.0% | 100.0% |
| 3200 | missing_vibration | 0.0% | 100.0% | 100.0% | 0.0% |
| 3200 | missing_current | 0.0% | 100.0% | 100.0% | 3.6% |
| 3200 | missing_temperature | 0.0% | 100.0% | 100.0% | 1.8% |
| 3200 | unflagged_vibration_feature_noise | 100.0% | 100.0% | 100.0% | 100.0% |
| 100 | missing_vibration | 0.0% | 100.0% | 100.0% | 29.1% |
| 100 | missing_current | 0.0% | 100.0% | 100.0% | 1.8% |
| 100 | missing_temperature | 0.0% | 100.0% | 100.0% | 1.8% |
| 100 | unflagged_vibration_feature_noise | 100.0% | 100.0% | 100.0% | 100.0% |

On complete inputs, reliability gating has the same weights as conditioned fusion. Any sensor-loss coverage advantage is an availability result, not proof of higher clean-data accuracy.
The no-control-XY ablation excludes the two acceleration channels the publisher identifies as having a later step change. It is reported independently rather than selected based on test performance.
Speed-specific views in results.json use the same routine threshold and previously seen speeds; leave-one-speed-out generalization has not been demonstrated.

## TinyML export and hardware boundary

- 10240 Hz candidate: 1975 clean/corrupted routine inputs, 0 C++ decision mismatches; maximum score difference 7.11e-15.
- 3200 Hz candidate: 1975 clean/corrupted routine inputs, 0 C++ decision mismatches; maximum score difference 3.55e-15.
- 100 Hz candidate: 1975 clean/corrupted routine inputs, 0 C++ decision mismatches; maximum score difference 3.55e-15.
- The predefined 100 Hz candidate exports the trained statistical detector to C++ and includes four held-out feature-replay examples.
- The Arduino sketch does not drive a motor, read physical sensors or estimate RUL. It measures feature-inference time only when executed on hardware.
- Python signal extraction has not been ported to the MCU. Offline resampling does not reproduce ADXL345 noise, sensor mounting, ACS712 behavior or a BO motor.
- ESP32 compilation is an implementation check; physical latency, energy, calibration and diagnostic accuracy still require measurements.

## Remaining work before a journal claim

1. Add transition-period data around January and April, plus more matched healthy days/assets. Suggested event phases are weak annotations, not direct measurements of physical fault onset.
2. Investigate temperature/duty and sensor-shift confounds; replicate on independent runs or another asset. Do not treat this pilot as cross-robot evidence.
3. Implement and test a genuine unseen-speed protocol and raw-signal sensor-corruption experiments.
4. Port and validate the required acquisition/DSP path, then measure end-to-end performance on the physical rig.
5. Report a method improvement only if controlled comparisons support it. Preserve negative results and identify the roles of preprocessing, context and sensor availability separately.

Source: [Sheffield KUKA dataset](https://doi.org/10.15131/shef.data.27368490.v1), CC BY 4.0. Label/channel details are recorded in verification/dataset_review_20261025/source_README.txt.
Reproduction commands and the pipeline flow are in research/kuka/README.md.

## Target compilation

ESP32 feature-replay build: passed. RAM: 21464 bytes; flash: 300481 bytes. The board was not flashed and physical timing/energy were not measured.
