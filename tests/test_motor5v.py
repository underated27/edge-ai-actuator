import csv
import json

import numpy as np
import pytest

from motor5v.capture import capture, parse_record, to_row
from motor5v.generate import dynamic_rms, generate, load_settings, sha256
from motor5v.schema import CONDITIONS, FEATURES


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    settings = load_settings()
    settings.update(virtual_motor_profiles=4, repeats_per_condition=1, seconds_per_run=30)
    path = tmp_path_factory.mktemp("motor5v") / "dataset"
    manifest = generate(path, settings)
    return path, manifest, settings


def test_grouped_splits_and_explicit_synthetic_provenance(dataset):
    path, manifest, _ = dataset
    assert manifest["data_origin"] == "synthetic"
    assert manifest["summary"]["run_count"] == 20
    assert manifest["summary"]["window_count"] == 600
    profile_sets = []
    for partition in ("train", "validation", "test"):
        with np.load(path/f"{partition}.npz", allow_pickle=False) as arrays:
            assert arrays["feature_columns"].tolist() == list(FEATURES)
            assert np.isfinite(arrays["X"]).all()
            assert set(arrays["y"]) <= set(CONDITIONS)
            assert "transition" not in arrays["y"]
            profile_sets.append(set(arrays["motor_id"]))
    assert not (profile_sets[0] & profile_sets[1] or profile_sets[0] & profile_sets[2] or profile_sets[1] & profile_sets[2])
    assert manifest["settings"]["normal_rpm_range"] == [90., 400.]
    assert manifest["settings"]["maximum_rpm"] == 500.
    assert "rpm" not in " ".join(FEATURES).lower()
    for filename, data in manifest["files"].items(): assert sha256(path/filename) == data["sha256"]


def test_raw_signals_reproduce_training_features_and_sensor_ranges(dataset):
    path, manifest, settings = dataset
    rows = list(csv.DictReader((path/"windows.csv").open()))
    for entry in manifest["runs"]:
        with np.load(path/entry["archive"], allow_pickle=False) as data:
            assert data["acceleration_m_s2"].shape == (30, 100, 3)
            assert data["current_a"].shape == (30, 100)
            assert np.max(np.abs(data["acceleration_m_s2"])) < 38
            assert ((data["adc_mv"] >= 100) & (data["adc_mv"] <= 2400)).all()
            assert (data["simulated_rpm"] <= 500).all()
            reference = dynamic_rms(data["acceleration_m_s2"], settings["gravity_filter_alpha"])
            selected = [row for row in rows if row["run_id"] == entry["run_id"]]
            np.testing.assert_allclose(reference, [float(row["vibration_rms_m_s2"]) for row in selected], rtol=0, atol=1e-12)
            adc_current = (data["adc_mv"].astype(float)/1000-settings["current_zero_v"])/settings["adc_volts_per_amp"]
            np.testing.assert_allclose(adc_current.mean(axis=1), [float(row["current_mean_a"]) for row in selected], atol=1e-14)
            np.testing.assert_allclose(data["current_a"], adc_current, atol=3e-8)
            assert all(row["rul_target_minutes"] == "" and row["failure_observed"] == "False" for row in selected)


def test_gravity_filter_matches_actual_firmware_recurrence():
    values = np.random.default_rng(5).normal(size=(3, 100, 3)) + [1, 2, 9]
    gravity = values[0, 0].copy(); sums = np.zeros(3)
    for w, window in enumerate(values):
        for sample in window:
            gravity += .02*(sample-gravity)
            sums[w] += np.sum((sample-gravity)**2)
    np.testing.assert_allclose(dynamic_rms(values), np.sqrt(sums/100), atol=1e-14)


def test_reproducibility_and_output_preservation(dataset, tmp_path):
    path, manifest, settings = dataset
    second = tmp_path/"repeated"
    duplicate = generate(second, settings)
    assert duplicate["summary"] == manifest["summary"]
    assert (path/"windows.csv").read_bytes() == (second/"windows.csv").read_bytes()
    before = (path/"windows.csv").read_bytes()
    with pytest.raises(FileExistsError): generate(path, settings)
    assert (path/"windows.csv").read_bytes() == before


def physical_record(**changes):
    data = dict(record_type="motor5v_window", schema_version=1, uptime_ms=1000,
        window_duration_ms=1000, motor_running=True, settling=False,
        vibration_rms_m_s2=.12, current_mean_a=-.2, temperature_c=30.,
        adc_mean_v=1.2315, current_zero_v=1.25, accel_samples=100, current_samples=100,
        sensors_valid=True, coverage_ok=True, accel_valid=True, current_valid=True, temperature_valid=True)
    data.update(changes)
    return data


@pytest.mark.parametrize("changes", [{}, {"current_mean_a": None}, {"accel_samples": 2},
    {"coverage_ok": False}, {"motor_running": False}, {"settling": True}, {"vibration_rms_m_s2": -1.}])
def test_recorded_data_preserves_missing_values_and_excludes_bad_windows(changes):
    record = parse_record(json.dumps(physical_record(**changes)))
    row = to_row(record, run_id="trial01", motor_id="motor01", condition="normal_running",
                 elapsed_seconds=0, label_confirmed=True)
    assert row["data_origin"] == "measured" and row["simulated_rpm"] == ""
    assert row["training_eligible"] == (not changes)
    assert row["rul_target_minutes"] == ""
    if changes.get("current_mean_a", 0) is None: assert row["current_magnitude_a"] is None


def test_capture_never_uses_health_or_risk_as_labels(tmp_path):
    records = ["# firmware started\n", json.dumps(physical_record()),
               json.dumps(physical_record(uptime_ms=2000, current_mean_a=None, sensors_valid=False))]
    output = tmp_path/"measured"
    metadata = capture(records, output, run_id="trial01", motor_id="motor01",
                       condition="normal_running", label_confirmed=True)
    assert metadata["rows"] == 2 and metadata["training_eligible_rows"] == 1
    rows = list(csv.DictReader((output/"windows.csv").open()))
    assert rows[1]["current_mean_a"] == "" and rows[1]["current_magnitude_a"] == ""
    assert all(row["data_origin"] == "measured" and row["partition"] == "unassigned" for row in rows)
    assert "health" not in " ".join(rows[0]) and "risk" not in " ".join(rows[0])
    with pytest.raises(FileExistsError): capture(records, output, run_id="trial01", motor_id="motor01")


def test_clock_reset_is_not_silently_merged_with_old_session(tmp_path):
    records = [json.dumps(physical_record(uptime_ms=n)) for n in [5000, 6000, 1000]]
    metadata = capture(records, tmp_path/"reset", run_id="trial", motor_id="motor")
    assert metadata["rows"] == 2 and metadata["end_reason"] == "board_reset_or_nonmonotonic_clock"
    records = [json.dumps(physical_record(uptime_ms=n)) for n in [2**32-1000, 0, 1000]]
    capture(records, tmp_path/"rollover", run_id="trial2", motor_id="motor")
    rows = list(csv.DictReader((tmp_path/"rollover/windows.csv").open()))
    assert [float(row["elapsed_seconds"]) for row in rows] == [0, 1, 2]


@pytest.mark.parametrize("changes", [{"temperature_c": float("nan")}, {"uptime_ms": "123"},
                                    {"schema_version": True}, {"motor_running": 1}])
def test_capture_rejects_malformed_records(changes):
    with pytest.raises(ValueError): parse_record(json.dumps(physical_record(**changes)))


def test_unverified_labels_never_enter_training(tmp_path):
    metadata = capture([json.dumps(physical_record())], tmp_path/"unlabelled", run_id="trial", motor_id="motor")
    assert metadata["training_eligible_rows"] == 0
