from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest

from dashboard.data import (DashboardDataError, RunChoice, discover_runs, history_data,
                            load_dashboard_run, make_snapshot)
from processing.filters import filter_vibration
from processing.fft import compute_spectrum
from schema import FAULT_LABELS


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "raw" / "default"
MODEL = ROOT / "ml" / "artifacts" / "default"


@pytest.fixture(scope="module")
def choices():
    return discover_runs(DATASET)


@pytest.fixture(scope="module")
def dashboard_run(choices):
    choice = next(choice for choice in choices if choice.run_id == "bearing_wear_000")
    return load_dashboard_run(choice, MODEL)


def test_discover_runs_is_canonical_and_complete(choices):
    assert len(choices) == 48
    assert [choice.fault for choice in choices[::12]] == list(FAULT_LABELS)
    assert choices[0].run_id == "healthy_000"
    assert choices[-1].run_id == "misalignment_011"
    assert all(choice.archive.is_file() for choice in choices)


@pytest.mark.parametrize("archive", ["../outside.npz", "/tmp/outside.npz", "wrong.txt"])
def test_discover_runs_rejects_unsafe_archives(tmp_path, archive):
    manifest = {"format_version": 1, "runs": [
        {"run_id": "healthy_000", "fault": "healthy", "archive": archive}
    ]}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(DashboardDataError, match="invalid run"):
        discover_runs(tmp_path)


def test_discover_runs_rejects_missing_or_malformed_manifest(tmp_path):
    with pytest.raises(DashboardDataError, match="manifest"):
        discover_runs(tmp_path)
    (tmp_path / "manifest.json").write_text("not-json", encoding="utf-8")
    with pytest.raises(DashboardDataError, match="cannot read"):
        discover_runs(tmp_path)


def test_run_replays_complete_causal_pipeline(dashboard_run):
    assert dashboard_run.count == 100
    assert dashboard_run.vibration.shape == dashboard_run.current.shape == (100, 1000)
    assert dashboard_run.choice.fault == "bearing_wear"
    assert len(dashboard_run.results) == 100
    assert dashboard_run.results[-1].predicted_fault == "bearing_wear"
    np.testing.assert_array_equal([result.cycle for result in dashboard_run.results],
                                  dashboard_run.cycles)
    assert dashboard_run.results[0].rul.status == "INSUFFICIENT_DATA"


def test_snapshot_uses_selected_raw_window_and_processing(dashboard_run):
    snapshot = make_snapshot(dashboard_run, 50)
    np.testing.assert_array_equal(snapshot.vibration, dashboard_run.vibration[50])
    np.testing.assert_array_equal(snapshot.current, dashboard_run.current[50])
    expected_filtered = filter_vibration(dashboard_run.vibration[50], dashboard_run.config)
    np.testing.assert_allclose(snapshot.filtered_vibration, expected_filtered)
    expected_spectrum = compute_spectrum(
        expected_filtered, dashboard_run.config["simulation"]["sample_rate_hz"],
        **dashboard_run.config["processing"]["fft"],
    )
    np.testing.assert_array_equal(snapshot.frequency_hz, expected_spectrum.frequency_hz)
    np.testing.assert_allclose(snapshot.vibration_amplitude, expected_spectrum.amplitude)
    assert snapshot.result is dashboard_run.results[50]


def test_snapshot_keeps_dropout_explicit(dashboard_run):
    vibration = dashboard_run.vibration.copy()
    vibration[3] = np.nan
    dropped = replace(dashboard_run, vibration=vibration)
    snapshot = make_snapshot(dropped, 3)
    assert np.isnan(snapshot.filtered_vibration).all()
    assert np.isnan(snapshot.vibration_amplitude).all()
    assert np.isfinite(snapshot.frequency_hz).all()


def test_history_stops_at_selected_cycle(dashboard_run):
    history = history_data(dashboard_run, 19)
    assert set(history) == {"cycle", "health_score", "failure_threshold", "fusion_score",
                            "vibration_weight", "current_weight", "temperature_weight"}
    assert all(value.shape == (20,) for value in history.values())
    np.testing.assert_array_equal(history["cycle"], dashboard_run.cycles[:20])
    np.testing.assert_allclose(history["health_score"],
                               [result.health_score for result in dashboard_run.results[:20]])
    total_weight = sum(history[f"{name}_weight"] for name in
                       ("vibration", "current", "temperature"))
    np.testing.assert_allclose(total_weight, 1)


@pytest.mark.parametrize("function", [make_snapshot, history_data])
@pytest.mark.parametrize("index", [-1, 100, 1.5, True])
def test_cycle_selection_validation(dashboard_run, function, index):
    with pytest.raises(DashboardDataError):
        function(dashboard_run, index)


def test_load_rejects_untrusted_choice_type():
    with pytest.raises(DashboardDataError, match="discover_runs"):
        load_dashboard_run(("x", "healthy", Path("missing")), MODEL)
