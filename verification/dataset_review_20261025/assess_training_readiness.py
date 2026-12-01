"""Attach publisher-suggested event phases to the read-only audit, not fault types.

Phase dates are transcribed from publisher README file 53222321. No label is
inferred from sensor values, month name, joint number or a fitted model. Filenames
provide recording timestamps; MATLAB opaque datetime objects are not decoded here.
"""
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BOUNDARIES = [
    ("2023-01-19T19:13:00", "publisher_healthy_phase"),
    ("2023-04-20T16:32:00", "publisher_oil_leaking_phase"),
    ("2023-04-24T13:00:00", "publisher_oil_partially_drained_phase"),
    ("2023-04-26T13:15:00", "publisher_oil_fully_drained_phase"),
]
PHASES = [phase for _, phase in BOUNDARIES] + ["publisher_post_crash_phase"]


def event_phase(timestamp):
    instant = datetime.fromisoformat(timestamp)
    for end, phase in BOUNDARIES:
        if instant <= datetime.fromisoformat(end):
            return phase
    return PHASES[-1]


def main():
    records = json.loads((ROOT / "audit_records.json").read_text())
    counts = Counter({name: 0 for name in PHASES})
    entries = []
    for record in records:
        phase = event_phase(record["timestamp_from_filename"])
        counts[phase] += 1
        windows = [condition["channels"]["RTD"] for condition in record["conditions"]]
        temperature = sum(window["mean_by_column"][1] * window["shape"][0] for window in windows) / sum(window["shape"][0] for window in windows)
        entries.append({"file": record["file"], "sha256": record["sha256"],
                        "timestamp_from_filename": record["timestamp_from_filename"],
                        "publisher_suggested_event_phase": phase,
                        "acceleration_sample_rate_hz": record["sample_rates_hz"]["Acc"],
                        "joint3_temperature_mean_c": temperature,
                        "below_publisher_39_5c_warmup_threshold": temperature < 39.5})
    # Deliberately trivial metadata rule: this is a confounding diagnostic, not
    # model validation, a preselected deployable rule or a fault detector.
    phase_by_rate = lambda row: PHASES[0] if row["acceleration_sample_rate_hz"] < 20000 else PHASES[-1]
    diagnostic_correct = sum(phase_by_rate(row) == row["publisher_suggested_event_phase"] for row in entries)
    by_folder = {}
    for folder in sorted({Path(row["file"]).parts[0] for row in entries}):
        selected = [row for row in entries if Path(row["file"]).parts[0] == folder]
        by_folder[folder] = {"files": len(selected), "phase_counts": dict(Counter(row["publisher_suggested_event_phase"] for row in selected)),
                             "below_39_5c": sum(row["below_publisher_39_5c_warmup_threshold"] for row in selected),
                             "joint3_temperature_range_c": [min(row["joint3_temperature_mean_c"] for row in selected),
                                                             max(row["joint3_temperature_mean_c"] for row in selected)]}
    result = {"source_doi": "10.15131/shef.data.27368490.v1",
              "label_source": "https://ndownloader.figshare.com/files/53222321",
              "source_readme_sha256": hashlib.sha256((ROOT / "source_README.txt").read_bytes()).hexdigest(),
              "boundary_policy": "Publisher's 'until' endpoints treated as inclusive; none of the supplied files is near a boundary.",
              "phase_endpoints": BOUNDARIES,
              "label_limitation": "Suggested event-phase labels, not independently measured fault types or failure times. Filename dates are not cross-validated against opaque MATLAB datetime objects.",
              "phase_counts": dict(counts), "by_folder": by_folder,
              "metadata_only_confound_diagnostic": {"rule": "Acc sample rate below 20 kHz => healthy phase, otherwise post-crash phase",
                                                     "correct": diagnostic_correct, "total": len(entries),
                                                     "fraction": diagnostic_correct / len(entries),
                                                     "scope": "Descriptive separation on this supplied subset, not held-out model accuracy."},
              "ready_for": ["Feature extraction and dataset adapter development", "Explicitly limited normal-only or binary event-phase pilot"],
              "not_ready_for": ["Confound-controlled journal accuracy claim from this subset alone", "Five-phase supervised classification", "Validated physical RUL estimation", "Direct deployment of KUKA fault labels onto a different motor"],
              "records": entries}
    (ROOT / "training_readiness.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "records"}, indent=2))


if __name__ == "__main__":
    main()
