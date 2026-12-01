"""Audit the generated data against raw signals, hashes and held-out groups."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from motor5v.generate import dynamic_rms, sha256
from motor5v.schema import CONDITIONS, FEATURES, ROW_COLUMNS


def audit(path):
    path = Path(path)
    manifest = json.loads((path/"manifest.json").read_text())
    if manifest["data_origin"] != "synthetic": raise ValueError("not a synthetic motor dataset")
    rows = list(csv.DictReader((path/"windows.csv").open()))
    if not rows or tuple(rows[0]) != ROW_COLUMNS: raise ValueError("unexpected window schema")
    for name, item in manifest["files"].items():
        if sha256(path/name) != item["sha256"]: raise ValueError(f"checksum mismatch: {name}")
    by_run = defaultdict(list)
    for row in rows:
        if row["data_origin"] != "synthetic" or row["label_basis"] != "generator_assumption":
            raise ValueError("missing synthetic provenance")
        if row["rul_target_minutes"] or row["failure_observed"] != "False":
            raise ValueError("unsubstantiated lifetime target")
        by_run[row["run_id"]].append(row)
    settings = manifest["settings"]
    maximum_rms_error = maximum_current_error = 0.
    for entry in manifest["runs"]:
        if sha256(path/entry["archive"]) != entry["sha256"]: raise ValueError("raw checksum mismatch")
        selected = by_run[entry["run_id"]]
        if len(selected) != settings["seconds_per_run"]: raise ValueError("incorrect run length")
        with np.load(path/entry["archive"], allow_pickle=False) as raw:
            if raw["acceleration_m_s2"].shape != (len(selected), 100, 3): raise ValueError("raw XYZ shape")
            if raw["current_a"].shape != (len(selected), 100): raise ValueError("raw current shape")
            if not all(np.isfinite(raw[key]).all() for key in
                       ("acceleration_m_s2", "current_a", "temperature_c")): raise ValueError("nonfinite sensor data")
            if np.abs(raw["acceleration_m_s2"]).max() >= 38: raise ValueError("clipped synthetic acceleration")
            adc = raw["adc_mv"].astype(float)/1000.
            current = (adc-settings["current_zero_v"])/settings["adc_volts_per_amp"]
            vibration = dynamic_rms(raw["acceleration_m_s2"], settings["gravity_filter_alpha"])
            expected_v = np.asarray([float(row["vibration_rms_m_s2"]) for row in selected])
            expected_i = np.asarray([float(row["current_mean_a"]) for row in selected])
            np.testing.assert_allclose(vibration, expected_v, rtol=0, atol=1e-12)
            np.testing.assert_allclose(current.mean(axis=1), expected_i, rtol=0, atol=1e-12)
            np.testing.assert_allclose(raw["temperature_c"], [float(row["temperature_c"]) for row in selected], rtol=0, atol=0)
            maximum_rms_error = max(maximum_rms_error, float(np.abs(vibration-expected_v).max()))
            maximum_current_error = max(maximum_current_error, float(np.abs(current.mean(axis=1)-expected_i).max()))
            for second, row in enumerate(selected):
                if row["condition_label"] != raw["condition_label"][second]: raise ValueError("label mismatch")
                if row["training_eligible"] != str(bool(raw["training_eligible"][second])): raise ValueError("eligibility mismatch")
            if entry["scenario"] == "stopped":
                if np.any(raw["simulated_rpm"] != 0): raise ValueError("stopped RPM must be zero")
            elif not ((raw["simulated_rpm"] >= settings["normal_rpm_range"][0]) &
                      (raw["simulated_rpm"] <= settings["maximum_rpm"])).all(): raise ValueError("RPM range")
    profile_sets, split_counts = [], {}
    for partition in ("train", "validation", "test"):
        selected = [row for row in rows if row["partition"] == partition and row["training_eligible"] == "True"]
        expected = np.asarray([[float(row[key]) for key in FEATURES] for row in selected], dtype=np.float32)
        with np.load(path/f"{partition}.npz", allow_pickle=False) as saved:
            if saved["feature_columns"].tolist() != list(FEATURES): raise ValueError("feature whitelist")
            np.testing.assert_array_equal(saved["X"], expected)
            np.testing.assert_array_equal(saved["y"], [row["condition_label"] for row in selected])
            np.testing.assert_array_equal(saved["run_id"], [row["run_id"] for row in selected])
            np.testing.assert_array_equal(saved["motor_id"], [row["motor_id"] for row in selected])
            if set(saved["y"]) != set(CONDITIONS): raise ValueError("condition missing from a split")
        profile_sets.append({row["motor_id"] for row in selected})
        split_counts[partition] = len(selected)
    if any(profile_sets[a] & profile_sets[b] for a, b in ((0, 1), (0, 2), (1, 2))):
        raise ValueError("virtual motor leakage between partitions")
    if len(rows) != manifest["summary"]["window_count"] or len(by_run) != manifest["summary"]["run_count"]:
        raise ValueError("manifest counts disagree")
    return {"status": "passed", "data_origin": "synthetic", "windows": len(rows), "runs": len(by_run),
            "raw_sample_instants": len(rows)*100, "feature_columns": FEATURES,
            "eligible_windows": split_counts, "profile_overlap_between_splits": 0,
            "raw_to_summary_max_vibration_error": maximum_rms_error,
            "raw_to_summary_max_current_error": maximum_current_error,
            "labels": dict(Counter(row["condition_label"] for row in rows)),
            "physical_rul_targets": 0, "measured_motor_trials": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    result = audit(args.path)
    text = json.dumps(result, indent=2, allow_nan=False)+"\n"
    if args.report:
        with args.report.open("x") as stream: stream.write(text)
    print(text, end="")


if __name__ == "__main__":
    main()
