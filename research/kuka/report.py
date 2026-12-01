"""Create a readable report from every predefined comparison, including failures."""
import argparse
import json
from pathlib import Path
from research.kuka.features import ROOT


def percentage(value):
    return 'Unavailable' if value is None else f'{100*value:.1f}%'


def generate(artifacts):
    artifacts=Path(artifacts)
    report=json.loads((artifacts/'results.json').read_text())
    manifest=json.loads((artifacts/'feature_manifest.json').read_text())
    export=json.loads((artifacts/'export_report.json').read_text()) if (artifacts/'export_report.json').exists() else None
    counts=report['split_counts']
    lines=['# KUKA multisensor TinyML research pilot','',
           'This is an experiment on recorded robot event phases, not a validated mechanical root-cause or lifetime predictor.',
           'The production simulated-data model and live motor firmware are unchanged.','',
           '## Data and fixed protocol','',f"- {report['records']} fingerprints, each containing six related motion segments.",
           f"- Healthy 25.6 kHz reference data span {report['healthy_high_rate_days']} recording days.",
           f"- Healthy train/calibration/test fingerprints: {counts['healthy_train']}/{counts['healthy_calibration']}/{counts['healthy_test']}.",
           f"- Event train/calibration/test fingerprints: {counts['event_train']}/{counts['event_calibration']}/{counts['event_test']}.",
           '- Normal detectors fit only healthy training records. Random Forest additionally uses the predefined June event training block.',
           '- All thresholds use the same healthy calibration false-alarm target. Event calibration labels are reserved and do not choose thresholds.',
           '- All motions and bandwidth variants of each fingerprint share its partition; recording days are disjoint.',
           '- Vibration, current and temperature are retained. The joint-6 current trigger is excluded.',
           '- Native data are filtered before resampling. The 100 Hz variant reduces both acceleration and current bandwidth.',
           '- These are whole-motion features available after the recorded motion; they do not validate one-second online decisions.',
           f"- Frozen protocol SHA-256: `{report['protocol_sha256']}`.",'']
    hundred=report['results']['100']
    matched=hundred['slices']['test_matched_25_6khz']
    overall=hundred['slices']['test_all_rates']
    noise=hundred['corruptions']['unflagged_vibration_feature_noise']['conditioned_reliable_fusion']
    lines += ['## Main findings and counterexamples','',
              f"- At 100 Hz on the matched-source test, fixed fusion raises {matched['fixed_fusion']['confusion_matrix'][0][1]} false alarms and conditioned fusion raises {matched['conditioned_reliable_fusion']['confusion_matrix'][0][1]} among only {matched['fixed_fusion']['healthy_records']} healthy fingerprints. Both detect all {matched['fixed_fusion']['event_records']} event fingerprints.",
              f"- Across the full 100 Hz test, the direction reverses: fixed fusion raises {overall['fixed_fusion']['confusion_matrix'][0][1]} false alarms and conditioned fusion raises {overall['conditioned_reliable_fusion']['confusion_matrix'][0][1]} among {overall['fixed_fusion']['healthy_records']} healthy fingerprints. The proposed correction therefore does not show a consistent improvement.",
              f"- Temperature alone attains {percentage(overall['temperature']['accuracy'])} event-phase classification accuracy here. This is a strong warning about temperature/recording-period separation; it does not prove mechanical diagnosis.",
              f"- With unflagged synthetic vibration-feature noise, reliable fusion's healthy false-alarm fraction is {percentage(noise['false_alarm_fraction'])}. The availability gate cannot identify arbitrary noisy-but-finite sensors.",
              '- Under a flagged single-modality loss, the reliable detector can continue producing scores. Coverage is distinct from correct decisions; the full false-alarm and recall results remain relevant.',
              '- This pilot establishes a reproducible implementation and exposes limitations. It does not yet establish a journal-level method improvement.','',
              '## Results on matched acquisition rates','',
              'The primary table includes only 25.6 kHz source recordings. This removes the direct low/high sampling-rate label shortcut, but temperature, calendar and single-robot trajectory confounds remain.',
              'The test class proportions are uneven. Accuracy and PR-AUC must be interpreted with prevalence, class recall, false alarms and the small healthy denominator.','']
    for rate,result in report['results'].items():
        selection=result['slices']['test_matched_25_6khz']
        first=next(iter(selection.values()))
        lines += [f'### Resampled acceleration: {rate} Hz','',
                  f"Held-out matched-source test: {first['healthy_records']} healthy-phase and {first['event_records']} event-phase fingerprints.",'',
                  '| Method | Macro F1 | Balanced accuracy | Event recall | Healthy false alarms | Coverage |',
                  '|---|---:|---:|---:|---:|---:|']
        for name,item in selection.items():
            lines.append(f"| {name} | {percentage(item.get('macro_f1'))} | {percentage(item.get('balanced_accuracy'))} | {percentage(item.get('event_recall'))} | {percentage(item.get('false_alarm_fraction'))} | {percentage(item['coverage'])} |")
        interval=selection['conditioned_reliable_fusion'].get('macro_f1_day_bootstrap_95_interval')
        if interval:
            lines += ['',f"Proposed fusion macro-F1 day-block bootstrap 95% interval: {percentage(interval[0])}–{percentage(interval[1])}. This interval is conditional on the supplied single-robot subset."]
        lines += ['',f"Temperature context outside three healthy-training standard deviations: {result['temperature_context_outside_training_3std_test_records']} test fingerprints.",'']
    lines += ['## Wider 100 Hz test','',
              'This supplementary test includes both source sampling rates: 55 healthy and 114 event-phase fingerprints. The larger healthy denominator exposes a reversal in the proposed correction benefit.','',
              '| Method | Macro F1 | Event recall | Healthy false alarms | Coverage |',
              '|---|---:|---:|---:|---:|']
    for name,item in overall.items():
        lines.append(f"| {name} | {percentage(item.get('macro_f1'))} | {percentage(item.get('event_recall'))} | {percentage(item.get('false_alarm_fraction'))} | {percentage(item['coverage'])} |")
    lines += ['', '## Sensor loss and unflagged feature noise','',
              'The following compares complete-input fusion with the detector that renormalizes weights across usable sensors. At least two usable sensor modalities are required in every motion. Unavailable results are not counted as healthy predictions.',
              'Perturbations are applied to extracted feature groups with explicit validity flags. They are not raw hardware fault experiments. Unflagged noise perturbs vibration features by three training IQR scales without changing validity flags.','',
              '| Rate | Perturbation | Fixed fusion coverage | Reliable fusion coverage | Reliable fusion event recall | Reliable fusion healthy false alarms |',
              '|---|---|---:|---:|---:|---:|']
    for rate,result in report['results'].items():
        for name,comparison in result['corruptions'].items():
            fixed=comparison['conditioned_fusion']; robust=comparison['conditioned_reliable_fusion']
            lines.append(f"| {rate} | {name} | {percentage(fixed['coverage'])} | {percentage(robust['coverage'])} | {percentage(robust.get('event_recall'))} | {percentage(robust.get('false_alarm_fraction'))} |")
    lines += ['', 'On complete inputs, reliability gating has the same weights as conditioned fusion. Any sensor-loss coverage advantage is an availability result, not proof of higher clean-data accuracy.',
              'The no-control-XY ablation excludes the two acceleration channels the publisher identifies as having a later step change. It is reported independently rather than selected based on test performance.',
              'Speed-specific views in results.json use the same routine threshold and previously seen speeds; leave-one-speed-out generalization has not been demonstrated.','',
              '## TinyML export and hardware boundary','']
    if export:
        for rate,result in export['variants'].items():
            lines.append(f"- {rate} Hz candidate: {result['fingerprints']} clean/corrupted routine inputs, {result['decision_mismatches']} C++ decision mismatches; maximum score difference {result['max_score_error']:.3g}.")
    lines += ['- The predefined 100 Hz candidate exports the trained statistical detector to C++ and includes four held-out feature-replay examples.',
              '- The Arduino sketch does not drive a motor, read physical sensors or estimate RUL. It measures feature-inference time only when executed on hardware.',
              '- Python signal extraction has not been ported to the MCU. Offline resampling does not reproduce ADXL345 noise, sensor mounting, ACS712 behavior or a BO motor.',
              '- ESP32 compilation is an implementation check; physical latency, energy, calibration and diagnostic accuracy still require measurements.','',
              '## Remaining work before a journal claim','',
              '1. Add transition-period data around January and April, plus more matched healthy days/assets. Suggested event phases are weak annotations, not direct measurements of physical fault onset.',
              '2. Investigate temperature/duty and sensor-shift confounds; replicate on independent runs or another asset. Do not treat this pilot as cross-robot evidence.',
              '3. Implement and test a genuine unseen-speed protocol and raw-signal sensor-corruption experiments.',
              '4. Port and validate the required acquisition/DSP path, then measure end-to-end performance on the physical rig.',
              '5. Report a method improvement only if controlled comparisons support it. Preserve negative results and identify the roles of preprocessing, context and sensor availability separately.','',
              'Source: [Sheffield KUKA dataset](https://doi.org/10.15131/shef.data.27368490.v1), CC BY 4.0. Label/channel details are recorded in verification/dataset_review_20261025/source_README.txt.',
              'Reproduction commands and the pipeline flow are in research/kuka/README.md.','']
    build_path=artifacts/'esp32_build_report.json'
    if build_path.exists():
        build=json.loads(build_path.read_text())
        lines += ['## Target compilation','',f"ESP32 feature-replay build: {build['status']}. RAM: {build['ram_used_bytes']} bytes; flash: {build['flash_used_bytes']} bytes. The board was not flashed and physical timing/energy were not measured.",'']
    path=artifacts/'RESEARCH_RESULTS.md'
    path.write_text('\n'.join(lines))
    print(path.resolve())
    return path


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--artifacts',type=Path,default=ROOT/'research/kuka/artifacts')
    generate(parser.parse_args().artifacts)
