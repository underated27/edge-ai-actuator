# Model card: healthy-reference Random Forest

## Intended use and evidence

An educational four-condition classifier for generated actuator signals, deployed as
Python and exported C++ feature inference. It is not validated on physical actuators.
The live 5 V motor rules and the KUKA event-state study are separate implementations.

## Contracts

The raw signal/health contract is the 11 fields in `schema.FEATURE_COLUMNS`:
vib_rms, vib_peak, crest_factor, dominant_frequency, low_band_energy,
high_band_energy, current_rms, current_mean, temperature, temperature_slope,
fusion_score. Their ordering is fixed.

The current forest consumes those 11 plus, in order, six relative changes
(RMS vibration, peak vibration, low-band energy, high-band energy, RMS current,
mean current), temperature change, and high-band energy fraction.
The relative formula is current/reference - 1. See `ml/commissioning.py` for the
19-input contract and the generated `embedded/model.h` enum.

Commissioning requires a complete independently verified healthy reference for the
same actuator. `--commission-simulation-start` explicitly uses a generated run's
known zero-severity starting window; it must not be applied blindly to measured data.
`reset()` retains the same actuator's reference; `reset(clear_baseline=True)` removes it.

## Training

Thirty trees, depth at most six, minimum two samples/leaf, random state 42.
Forty-eight runs comprise 12 per condition and 100 windows/run. Complete runs are
assigned 32/8/8 to train/validation/test, preventing within-run split leakage.
Fault severity, labels, run IDs and timestamps are annotations, not classifier inputs.

## Recorded results

| Dataset view | Accuracy | Scope |
|---|---:|---|
| Validation | 95.875% | 800 windows / 8 complete runs |
| Saved test | 92.5% | 800 windows / 8 complete runs |
| Extra seed 20261011 | 91.6875% | 1,600 windows / 16 generated runs |
| Extra seed 20261012 | 88% | 1,600 windows / 16 generated runs |

The representation was developed after examining the original model's test results.
The saved split is therefore not an untouched evaluation of the entire development
process. Extra seeds remain same-simulator checks. Per-class test recall is healthy
97.5%, bearing wear 94.5%, imbalance 94.5%, misalignment 83.5%.

The original 11-input model remains under `ml/artifacts/default` (74% saved test
accuracy); the current model is under `ml/artifacts/commissioned`.
Load Joblib artifacts only from a trusted source. The loader checks expected hashes
and schema; that is not a sandbox for untrusted pickle content.

## Health, risk and RUL

Fusion normalizes fixed illustrative anchors and weights sensor anomalies by
observation reliability. Base weights are vibration 0.5, current 0.3, temperature 0.2.
Health = clip(100*(1-fusion), 0, 100). Risk is LOW at >=70, MEDIUM at >=40, HIGH below40.
These outputs do not use classifier confidence as a degradation measurement.

RUL is a causal linear health extrapolation using up to 15 recent observations,
at least five valid points, degradation rate >0.05 health points/cycle and R-squared
at least0.25. Failure health is20. Flat, improving, missing or poorly fitted histories
return an explanatory unavailable status. It is an illustrative projection in cycles,
not a trained or physically validated lifetime model.

## Deployment limits

The default Wokwi firmware consumes templates/adapter features rather than measured
high-rate FFT inputs. Host export parity does not establish raw DSP parity, board
latency, power use, electrical safety or diagnostic accuracy on actual machines.
Early zero/low-severity windows intentionally retain their run fault label and can
be indistinguishable from healthy windows. Report accuracy by run and fault stage
alongside overall metrics when extending this work.
