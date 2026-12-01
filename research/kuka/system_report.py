"""Describe the implemented diagnosis/forecast extension without inflating results."""
import argparse
import json
from pathlib import Path
from research.kuka.features import ROOT


def generate(artifacts):
    root=Path(artifacts)/'diagnosis_forecast'
    report=json.loads((root/'results.json').read_text())
    diagnosis=report['diagnosis']
    lines=['# '+report['project_title'],'',
           '## Implemented system','',
           'Vibration + current + temperature → named signal features → diagnosis of supported states and a condition index derived from measurements → chronological condition forecast → research dashboard / ESP32 feature replay.','',
           'The original topic is retained. This extension adds explicit diagnosis and predictive components to the real-data pipeline. It does not establish physical root-cause diagnosis or a validated wear/lifetime model.','',
           '| Component | Current implementation | Evidence boundary |',
           '|---|---|---|',
           '| Mechanical diagnosis demonstration | Existing simulated healthy, bearing-wear, imbalance and misalignment model remains in the main project | Simulator results are separate from KUKA results |',
           '| Real-data state diagnosis | Healthy-reference phase, post-crash phase, unknown, ambiguous and sensor-unavailable states | Publisher-suggested event labels, not confirmed fault causes |',
           '| Degradation prediction prototype | Forecast of a derived condition indicator at a fixed 150-minute horizon | Index variation is a proxy; physical degradation is not measured |',
           '| Edge AI | Exported C++ diagnostic, index and forecast heads with separate ESP32 replay | Recorded features; live acquisition/DSP and physical testing remain |','',
           'All three sensor types are retained. The diagnostic and condition-index heads require complete inputs because their definitions were fitted on complete sensor data. The earlier anomaly detector can still score two usable modalities; it does not impute missing values into a mechanical diagnosis.','',
           '## Supported-state diagnosis','',
           f"The unchanged binary forest is calibrated using {diagnosis['calibration_counts'][0]} healthy and {diagnosis['calibration_counts'][1]} post-crash calibration routines. Its class scores are not presented as calibrated fault probabilities.",
           'Class-specific score sets can yield a single supported state, no state (unknown), or several states (ambiguous). Time-dependent distribution shifts mean nominal calibration coverage is not guaranteed.','',
           '| Test outcome | Routines |','|---|---:|',
           f"| Total evaluated | {diagnosis['records']} |",
           f"| Correct single-state outputs | {diagnosis['singleton_correct_records']} |",
           f"| Incorrect single-state outputs | {diagnosis['singleton_wrong_records']} |"]
    for name,count in diagnosis['status_counts'].items():
        if name!='SUPPORTED_STATE': lines.append(f'| {name} | {count} |')
    lines += ['',f"Single-state coverage is **{100*diagnosis['supported_state_coverage']:.1f}%**. The absence of errors among accepted cases is not 100% overall diagnostic accuracy: most test routines are unknown. This head is not yet a dependable general fault diagnostic.",'',
              '| Documented state | Test routines | Correct single-state outputs |','|---|---:|---:|']
    for name,values in diagnosis['per_documented_state'].items():
        lines.append(f"| {name} | {values['records']} | {values['correct_singletons']} |")
    lines += ['', 'Bearing wear, imbalance, misalignment and lubrication fault causes remain unsupported by this particular real-data head. Adding January/April event-phase data would broaden the experimental labels; confirming mechanical causes needs appropriate reference evidence.','',
              '## Causal condition forecast','',
              f"The index reference uses only {report['indicator_reference_records']} healthy training routines from October 2022, before either forecast test period. Its fixed 0.5/0.3/0.2 sensor fusion is scaled from healthy feature deviations. The index ranges from 0 to 50; it is not a percentage of physical wear or remaining health.",
              'Each predictor uses five prior routines, the slope/variation of their index history, timing and all three sensor-score groups. Large gaps are rejected. The target is a recorded point at 150 ± 20 minutes; actual target timing and future measurements are excluded from inputs.',
              'Entire history/target windows are kept within their calendar partition. Healthy references, feature scaling and regression fitting use training records only.','',
              '| Evaluation period | Training windows | Calibration windows | Test windows | Persistence MAE | Learned Ridge MAE |','|---|---:|---:|---:|---:|---:|']
    for name,fold in report['forecast_folds'].items():
        test=fold['metrics']['test'];counts=fold['counts']
        lines.append(f"| {name} | {counts['train']} | {counts['calibration']} | {counts['test']} | {test['persistence']['mae_condition_index_units']:.4f} | {test['ridge']['mae_condition_index_units']:.4f} |")
    lines += ['', '**The learned model has higher error than persistence in both periods.** It has not demonstrated a prediction improvement. All four methods, including the train-mean and linear-trend controls, remain in the saved results.',
              'These tests forecast variation within recorded operating phases. They do not demonstrate prediction of a healthy-to-failure transition. The one-robot trajectory, sparse observations and temperature/period confounds limit the interpretation.',
              'The later calibration block contains only nine eligible overlapping windows. No calibrated prediction intervals are supplied. The first feasibility protocol was archived before completing forecast evaluation because a one-day calibration block left only one eligible window; revision 2 expands that block to two days.',
              'The latest archived routine has insufficient uninterrupted five-record history, so a new forecast is explicitly unavailable there. The dashboard instead permits review of valid historical forecast origins. No measurements are invented across the gap.','',
              '## Remaining useful life','',
              '`physical_rul` remains null with status `UNVALIDATED_NO_FAILURE_TARGET`. Neither the end of the recording nor a guessed lifetime is used as a failure target. Simulated RUL demonstrations remain separate from this evidence.','',
              '## Edge implementation and verification','']
    export_path=root/'export_report.json'
    if export_path.exists():
        e=json.loads(export_path.read_text())
        lines += [f"- {e['routine_inputs']} clean/missing-sensor routine inputs: {e['diagnostic_status_mismatches']} C++ diagnostic status mismatches.",
                  f"- Maximum condition-index discrepancy: {e['max_condition_index_error']:.3g}.",
                  f"- {e['forecast_inputs']} forecast inputs: maximum C++ point-forecast discrepancy {e['max_forecast_error']:.3g}.",
                  f"- {e.get('history_feature_cases',0)} valid/invalid history feature cases checked across Python and C++."]
    build_path=root/'esp32_build_report.json'
    if build_path.exists():
        b=json.loads(build_path.read_text())
        lines.append(f"- ESP32 compile: {b['status']}; RAM {b['ram_used_bytes']} bytes, flash {b['flash_used_bytes']} bytes.")
    lines += ['- The board was not flashed. No physical timing, energy, raw-DSP or diagnostic validation is claimed.',
              '- The separate replay sketch has no motor-control instructions and prints event-state codes and a derived condition forecast, with no physical RUL.','',
              '## Review and reproduce','',
              'The main research dashboard now uses the exact project title and adds Supported-state diagnosis and Degradation proxy forecast tabs. All earlier comparisons and their negative results remain available.','',
              'From `edge-ai-actuator`:','',
              '```sh',
              '.venv/bin/python -m research.kuka.system',
              '.venv/bin/python -m research.kuka.system_export',
              '.venv/bin/python -m research.kuka.system_report',
              '.venv/bin/streamlit run research/kuka/dashboard.py',
              '```','',
              'To build the separate replay, change into `research/kuka` and run `pio run --project-conf platformio-system.ini`. This does not upload to the board.','',
              'Output files in this directory include protocol.lock.json, system.joblib, results.json, diagnosis_predictions.json, condition_history.json, forecast_predictions.json, system_model.h and export_report.json. Source model and feature hashes are retained.','',
              '## What is still needed for the original topic','',
              '1. More labeled state/fault examples and independent data for calibrating unknown/ambiguous decisions; current accepted-state coverage is too low.',
              '2. Longitudinal measurements with a genuine wear/performance reference, including meaningful transitions, before interpreting the condition forecast as physical degradation prediction.',
              '3. A forecast method that beats persistence on new held-out data. More complex models should be justified by data and evaluation, not by the title alone.',
              '4. Live acquisition/DSP integration and measurements on the physical rig; KUKA-trained models do not establish BO-motor diagnosis.',
              '5. A separate new test set for journal validation: these extensions were developed after the original pilot was examined.','',
              'Source: [Sheffield KUKA dataset](https://doi.org/10.15131/shef.data.27368490.v1), CC BY 4.0. Event-phase labels and channel definitions follow the publisher documentation retained in verification/dataset_review_20261025.','']
    path=root/'SYSTEM_RESULTS.md';path.write_text('\n'.join(lines));print(path.resolve());return path


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--artifacts',type=Path,default=ROOT/'research/kuka/artifacts')
    generate(parser.parse_args().artifacts)
