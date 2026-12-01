# Three-sensor 5 V motor dataset verification — 29 October 2026

- Data origin: **synthetic**, not acquired from a physical motor and not KUKA data.
- User inputs: 5 V; normal 90–400 RPM; maximum 500 RPM; existing ADXL345,
  ACS712-5A and DS18B20 wiring. Current, vibration/noise and thermal behavior are
  explicitly assumed in `motor5v/assumptions.json`.
- Generated 120 runs, 14,400 one-second windows and 1,440,000 100 Hz sample
  instants. Temperature is one sample per window.
- Usable split rows: train 8,130; validation 1,647; test 3,236. Transitions and
  startup are retained in CSV and excluded from these matrices.
- Full dataset audit passed: all hashes, finite raw signals, sensor shapes, labels,
  profile separation, exact CSV/split alignment, and waveform-to-summary checks.
  Maximum vibration RMS/current mean reconstruction error: 0.0 in float64.
- No virtual motor profile crosses train/validation/test partitions.
- The model feature whitelist contains only measured-compatible vibration RMS,
  current magnitude and temperature. RPM/labels/provenance/time/H/R/RUL are not
  classifier inputs. No remaining-life targets or failure events were invented.
- Full project regression suite: **356 tests passed**. Includes real sketch JSON
  generation parsed by the recorder, sensor validity, labels, raw reproduction,
  clock reset/wrap behavior and both LCD sizes.
- Updated physical Arduino sketch compiled using ESP32 Dev Module core 3.3.12:
  331,620 bytes program storage; 24,332 bytes global/static RAM.
- Optional recorder captures raw serial logs and measured summary CSV, never starts
  the motor automatically, preserves missing values, and keeps unconfirmed labels
  ineligible for training. It requires updated JSON firmware or a saved JSON log.

No upload, physical acquisition, model training or model replacement was performed.
Actual motor current, sensor calibration, vibration mounting and effective sample
timing still require measured trials. Synthetic condition labels do not establish
mechanical root causes or physical remaining life.
