# Dataset training and journal assessment

Assessed on 25 October 2026. **We can train a limited pilot, but the supplied subset
is not yet a sound basis for a journal accuracy claim.** The best next step is a
real-data anomaly-detection study with an explicit test of operating-condition and
sensor-quality robustness. No new fault classifier was fitted during this audit.

## What was inspected

All 371 MATLAB files were loaded, their numeric arrays checked, and file hashes
recorded. There were no load failures, nonfinite sensor values, constant channel
columns, unexpected channel shapes or exact duplicate file hashes. This verifies
basic data integrity, not sensor calibration or physical correctness. Across the
files there are 2,226 motion segments; these are related observations from a single
robot, not 2,226 independent robots or failure experiments.

| Local folder | Files | Raw size, decimal GB | Acceleration rate | Publisher-suggested phase |
|---|---:|---:|---:|---|
| October 2022 | 228 | 7.49 | 10,240 Hz | Healthy |
| June 2023 | 47 | 4.01 | 25,600 Hz | Post-crash |
| October 2023 | 96 | 8.20 | 25,600 Hz | Post-crash |
| Total | 371 | 19.70 | Two rates | 228 healthy-phase / 143 post-crash-phase |

Each file contains joint-2 and joint-3 motions at 10%, 50% and 100% speed. Within
each motion are six acceleration columns, three current columns and three
temperature columns. The two groups of three acceleration axes measure joints 2
and 3; they are not six axes of the moving joint. The third current channel is the
joint-6 acquisition trigger and should be excluded from diagnostic inputs.
Current samples are approximately 1 kHz and temperature samples 1 Hz; use each
file's `Props` values rather than assuming all modalities share a clock.
Channel definitions are documented in the [publisher README](https://ndownloader.figshare.com/files/53222321).

## Labels and the three most important limitations

**Only two event phases are present.** The publisher supplies suggested phase
boundaries in the README, rather than labels inside each MAT file:

| Suggested phase | End timestamp in the publisher's experiment calendar | Files here |
|---|---|---:|
| Healthy | 19 January 2023, 19:13 | 228 |
| Oil leaking | 20 April 2023, 16:32 | 0 |
| Oil partially drained | 24 April 2023, 13:00 | 0 |
| Oil fully drained | 26 April 2023, 13:15 | 0 |
| Post-crash | Remaining recordings | 143 |

The audit's separate `training_readiness.json` maps filenames to these suggested
phases. These are event-history annotations, not measured bearing-wear, imbalance
or misalignment diagnoses. Filename timestamps were not cross-checked against the
opaque MATLAB datetime objects. None of the local files is close to a phase boundary.
The source and its hash are saved with the assessment.

**Acquisition settings perfectly separate the available labels.** A descriptive
rule using only acceleration sampling rate—below 20 kHz for healthy phase, otherwise
post-crash—matches 371 of 371 supplied records. This is a confounding diagnostic,
not a trained model or a held-out accuracy result. A model could learn the change
in acquisition regime, recording period or temperature instead of a fault signature.
Resampling helps standardize inputs but does not prove that this confounding is gone.

**Temperature filtering changes the evaluation population drastically.** Applying
the publisher's suggested 39.5 °C joint-3 warm-up threshold to the duration-weighted
temperature means of these motion segments would exclude:

- 1 of 228 October 2022 records;
- 31 of 47 June 2023 records;
- all 96 October 2023 records.

That leaves 227 healthy-phase and 16 post-crash-phase records. Do not silently apply
this filter and claim an October generalization test. Investigate cold/warm regimes,
report exclusions and distinguish temperature effects from robot condition.
The publisher also flags a later shift in two joint-2 acceleration channels; control
joint readings therefore need quality checks and an exclusion/robustness experiment.

## What can be trained

| Task | Assessment |
|---|---|
| Feature extraction and a data loader | Ready now |
| Normal-only anomaly detection | Pilot possible; confirm healthy reference coverage and quantify the confounds |
| Healthy-phase vs post-crash-phase classification | Pilot possible; its score alone would not establish fault detection |
| Five-phase classification | Requires additional event-period recordings |
| Bearing wear / imbalance / misalignment classification | These are not the supplied labels |
| Physical remaining useful life | No defensible failure-time target established here |

The [original CASE 2024 study](https://eprints.whiterose.ac.uk/id/eprint/213611/1/Equipment%20Health%20Monitoring%20for%20Industrial%20Robotic%20Arms.pdf)
already evaluated conventional models and an LSTM autoencoder, reporting 98.52%
anomaly-detection accuracy. It reports no catastrophic failure during its trials
and identifies run-to-failure data as a requirement for developing RUL capability.
Its scores should not be compared numerically with a new experiment using different
records and splits.

Elapsed time, the date of the final recording, a guessed wear curve and an assumed
120-minute motor lifetime are not measured RUL ground truth. Keep the existing
simulated RUL display separate from research performance claims.

## Recommended paper direction

Working topic: **Operating-condition-aware multisensor anomaly detection for
robotic actuators with reliable inference under sensor degradation.**

The research question should be testable: can conditioning on speed and temperature,
and accounting for sensor reliability, reduce false alarms and preserve detection
performance on later recording periods and degraded sensor inputs, compared with
simple feature concatenation and individual sensors?

This is a proposed contribution, not an established novelty claim. The
[2025 DCAF paper](https://www.nist.gov/publications/dcaf-cross-attention-guided-dynamic-feature-fusion-robotic-anomaly-detection-position)
already investigates dynamic cross-attention fusion and transfer using Sheffield
and NIST data. Merely adding sensor fusion, an attention block or a neural network
would not distinguish this work. The potential contribution is the measured
robustness, an explicit treatment of acquisition/temperature confounds, and a
reproducible deployment/evaluation protocol. A broader related-work review remains
necessary before fixing the final novelty statement.

## Experiments that would support this direction

1. **Fill the most important data gaps first.** Add verified healthy recordings at
   25.6 kHz, for example from November or December 2022, to break the current
   sampling-rate/phase association. Add January 2023 around the oil-leak transition
   and April 2023 around the oil interventions and crashes. Add May 2023 if needed
   for development of the post-crash regime. Select a manageable subset covering
   the relevant conditions; the full repository is much larger than the files here.
   Additional recordings have not been downloaded by this audit.

2. **Build an explicit real-data adapter.** Respect joint/motion/channel identities,
   acceleration units, modality clocks and differing segment lengths. Extract
   statistical and spectral features at native rates with consistent definitions,
   or apply anti-alias filtering before resampling acceleration to a common rate.
   A 10.24 kHz common-rate study must use bands below its 5.12 kHz Nyquist limit.
   Do not concatenate different motions into one FFT or upsample temperature and
   treat the interpolated values as independent observations. The existing
   simulated-data model weights and thresholds require replacement and validation.

3. **Start with small, reproducible baselines.** Compare a robust statistical
   detector, Isolation Forest and One-Class SVM. For a supervised phase task,
   include a compact Random Forest. Add an autoencoder only when enough independent
   recordings and a justified sequential sampling protocol are available. A larger
   network is not the first remedy for this dataset's confounds.

4. **Test the proposed contribution in separate steps.** Compare vibration only,
   current only, temperature only, fixed fusion, feature concatenation, conditioned
   features and conditioned features with reliability gating. Include temperature-
   and acquisition-only diagnostic baselines. Repeat with the documented suspect
   acceleration channels excluded. Test noise, missing channels, flatlines and
   clipping; clearly mark injected sensor corruptions as synthetic perturbations,
   not newly observed mechanical faults.

5. **Freeze a defensible evaluation.** Group every motion/window from a fingerprint
   into the same partition and use recording-day/time blocks. Fit normalization,
   feature selection and temperature correction on training records only. Set
   detector thresholds using separate development data with a stated false-alarm
   target. Keep later periods for final testing, and evaluate leave-one-speed-out
   transfer separately from ordinary within-speed detection. A strictly future
   test containing unseen phases suits anomaly detection; a supervised classifier
   cannot recognize classes it never saw during training. Avoid claiming
   cross-robot generalization from this single robot.

6. **Report useful outcomes.** Include event recall, precision, macro F1 where
   applicable, PR-AUC, false alarms per fingerprint and performance by speed,
   temperature regime and recording period. Report uncertainty using recording-day
   blocks, not independent resampling of highly correlated signal windows. Alarm
   delay relative to a documented event can be reported when dense records exist;
   it does not establish the unknown physical onset of damage. Raw fingerprint
   recordings do not by themselves justify a continuous false-alarms-per-hour claim.

7. **Add physical deployment evidence if it is part of the claim.** Measure actual
   sensor sampling regularity, preprocessing and inference latency, RAM/flash,
   missing-input behavior and replay-to-device consistency. Measure energy only
   with suitable instrumentation. Compilation and Wokwi demonstrate implementation,
   not the accuracy of a physical fault detector.

## Connection to the current hardware

`FinalESD/FinalESD.ino` sets the ADXL345 to 100 Hz and schedules current/acceleration
reads roughly every 10 ms. The live-condition demo also documents approximately
100 Hz operation. That acquisition path cannot reproduce the kHz vibration bands
in this dataset. Even the ADXL345's specified maximum output rate is 3.2 kHz, with
bandwidth half the output rate; see the [manufacturer datasheet](https://www.analog.com/media/en/technical-documentation/data-sheets/ADXL345.pdf).

Choose either a full-band offline dataset study with an appropriate acquisition
upgrade, or a separate low-bandwidth deployment experiment that restricts and
revalidates its features. A 100 Hz path needs a band below 50 Hz, with anti-alias
control and measured timing. Downsampling cannot demonstrate that a different
accelerometer, motor, mounting and current sensor share the KUKA distribution.
Collect independent labeled trials on the physical rig before claiming that a
KUKA-trained classifier diagnoses the BO motor.

## Publication fit

Choose the journal after the central result is clear. **Measurement** and
**IEEE Transactions on Instrumentation and Measurement** are conditional candidates
if the work demonstrates an actual improvement in measurement or monitoring
performance. Their [Measurement guidance](https://shop.elsevier.com/journals/measurement/0263-2241)
and [TIM author guidance](https://ieee-ims.org/publication/ieee-tim/information-authors)
make clear that simply applying an ML algorithm is insufficient for their scopes.
This assessment does not establish acceptance likelihood or journal readiness.

Prioritize a controlled, reproducible result over a target accuracy percentage.
A useful outcome could be fewer false alarms under temperature changes with
verified sensor-failure handling, even if ordinary classification accuracy barely
changes. The present project is a useful implementation base; the experiment and
evidence above are the work needed to make it a research contribution.

## Saved evidence and reproducibility

- `audit_datasets.py`: full-file integrity/schema audit; read-only source access.
- `audit_summary.json` and `audit_records.json`: counts, rates, shapes, statistics
  and SHA-256 hashes for all supplied files.
- `assess_training_readiness.py` and `training_readiness.json`: suggested phase
  mapping, the sampling-rate confound diagnostic and temperature exclusions.
- `source_README.txt` and `source_metadata.json`: publisher documentation and
  bibliographic/license information retrieved for this assessment.

Dataset citation: Moore and Sawyer (2025), University of Sheffield,
[DOI 10.15131/shef.data.27368490.v1](https://doi.org/10.15131/shef.data.27368490.v1).
The publisher identifies its license as CC BY 4.0. Credit the dataset and original
research, and document transformations when publishing derived material.

To reproduce from `edge-ai-actuator`:

```sh
.venv/bin/python verification/dataset_review_20261025/audit_datasets.py
.venv/bin/python verification/dataset_review_20261025/assess_training_readiness.py
```

The raw datasets, trained production models, firmware and dashboards were not
modified during this assessment.
