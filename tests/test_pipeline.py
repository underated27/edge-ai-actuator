import json
import subprocess
import sys

import numpy as np
import pytest

from ml.health import assess_health
from ml.rul import estimate_rul
from ml.train import load_model_bundle
from pipeline import ActuatorMonitor
from processing.fusion import extract_and_fuse
from schema import FAULT_LABELS, FEATURE_COLUMNS, SENSOR_FEATURE_GROUPS, SENSOR_NAMES, UNAVAILABLE_FAULT


MODEL = "ml/artifacts/default"
RUN = "data/raw/default/bearing_wear_000.npz"


@pytest.fixture(scope="module")
def bundle():
    return load_model_bundle(MODEL)[0]


@pytest.fixture
def monitor(bundle):
    return ActuatorMonitor(bundle)


def load_run(path=RUN):
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def test_full_run_matches_independent_stages(monitor):
    run = load_run()
    count = 20
    results = monitor.process_run(
        run["vibration"][:count], run["current"][:count], run["temperature"][:count],
        run["cycle"][:count], run["elapsed_seconds"][:count])
    expected_fusion, _ = extract_and_fuse(
        run["vibration"][:count], run["current"][:count], run["temperature"][:count],
        run["elapsed_seconds"][:count], monitor.config)
    np.testing.assert_allclose(np.stack([result.feature_values for result in results]),
                               expected_fusion.values)
    expected_predictions = monitor.model.predict(expected_fusion.values)
    assert [result.predicted_fault for result in results] == expected_predictions.tolist()
    expected_health = assess_health(expected_fusion.fusion_score, monitor.config)
    np.testing.assert_allclose(monitor.health_history, expected_health.health_score)
    for index, result in enumerate(results):
        point = estimate_rul(run["cycle"][:index + 1], expected_health.health_score[:index + 1], monitor.config)
        assert result.rul == point
        assert result.risk == expected_health.risk[index]
        assert result.fusion_score == pytest.approx(expected_fusion.fusion_score[index])
        assert result.classification_available
        assert list(result.fault_probabilities) == list(FAULT_LABELS)
        assert sum(result.fault_probabilities.values()) == pytest.approx(1)
    np.testing.assert_array_equal(monitor.cycles, run["cycle"][:count])
    assert not results[0].temperature_slope_available
    assert all(result.temperature_slope_available for result in results[1:])


def test_process_archive_and_reset(monitor):
    first = monitor.process_archive(RUN)
    assert len(first) == 100 and len(monitor.cycles) == 100
    second = monitor.process_archive(RUN)
    assert len(second) == 100 and len(monitor.cycles) == 100
    for a, b in zip(first, second):
        np.testing.assert_array_equal(a.feature_values, b.feature_values)
        assert a.predicted_fault == b.predicted_fault
        assert a.rul == b.rul


def test_partial_sensor_dropout_keeps_health_but_blocks_classifier(monitor):
    run = load_run()
    vibration = run["vibration"][0].copy()
    vibration[:] = np.nan
    result = monitor.process(vibration, run["current"][0], run["temperature"][0], 0, 0)
    assert result.predicted_fault == UNAVAILABLE_FAULT
    assert not result.classification_available
    assert result.fault_probabilities == {}
    assert result.fusion_available and result.health_available
    assert result.sensor_usable == {"vibration": False, "current": True, "temperature": True}
    assert result.weights["vibration"] == 0
    assert sum(result.weights.values()) == pytest.approx(1)
    for feature in SENSOR_FEATURE_GROUPS["vibration"]:
        assert np.isnan(result.features[feature])
    payload = result.to_dict()
    assert payload["prediction"]["fault"] == "UNAVAILABLE"
    assert payload["features"]["vib_rms"] is None
    json.dumps(payload, allow_nan=False)


def test_all_sensor_dropout_is_explicitly_unavailable(monitor):
    missing = np.full(1000, np.nan)
    result = monitor.process(missing, missing, np.nan, 0, 0)
    assert not result.classification_available
    assert not result.fusion_available
    assert not result.health_available
    assert result.predicted_fault == UNAVAILABLE_FAULT
    assert result.risk == "UNAVAILABLE"
    assert result.rul.status == "CURRENT_HEALTH_UNAVAILABLE"
    assert not result.rul.available
    payload = result.to_dict()
    assert payload["fusion"]["score"] is None
    assert payload["health"]["score"] is None
    assert payload["rul"]["cycles"] is None
    json.dumps(payload, allow_nan=False)


def test_temperature_dropout_breaks_one_following_slope(monitor):
    run = load_run()
    first = monitor.process(run["vibration"][0], run["current"][0], run["temperature"][0], 0, 0)
    missing = monitor.process(run["vibration"][1], run["current"][1], np.nan, 1, 60)
    following = monitor.process(run["vibration"][2], run["current"][2], run["temperature"][2], 2, 120)
    recovered = monitor.process(run["vibration"][3], run["current"][3], run["temperature"][3], 3, 180)
    assert not first.temperature_slope_available
    assert not missing.temperature_slope_available
    assert not following.temperature_slope_available
    assert following.features["temperature_slope"] == 0
    assert recovered.temperature_slope_available
    assert not missing.classification_available and following.classification_available


def test_failed_call_does_not_mutate_state(monitor):
    run = load_run()
    monitor.process(run["vibration"][0], run["current"][0], run["temperature"][0], 1, 60)
    old_cycles, old_health = monitor.cycles.copy(), monitor.health_history.copy()
    with pytest.raises(ValueError, match="strictly greater"):
        monitor.process(run["vibration"][1], run["current"][1], run["temperature"][1], 1, 120)
    np.testing.assert_array_equal(monitor.cycles, old_cycles)
    np.testing.assert_array_equal(monitor.health_history, old_health)
    with pytest.raises(ValueError):
        monitor.process(np.zeros(999), run["current"][1], run["temperature"][1], 2, 120)
    np.testing.assert_array_equal(monitor.cycles, old_cycles)
    np.testing.assert_array_equal(monitor.health_history, old_health)


@pytest.mark.parametrize("cycle,time", [(True, 0), (-1, 0), (np.nan, 0), (0, True), (0, -1), (0, np.inf)])
def test_invalid_cycle_or_time(monitor, cycle, time):
    run = load_run()
    with pytest.raises(ValueError):
        monitor.process(run["vibration"][0], run["current"][0], run["temperature"][0], cycle, time)
    assert len(monitor.cycles) == 0


def test_time_must_increase_independently_of_cycle(monitor):
    run = load_run()
    monitor.process(run["vibration"][0], run["current"][0], run["temperature"][0], 0, 60)
    with pytest.raises(ValueError, match="timestamp"):
        monitor.process(run["vibration"][1], run["current"][1], run["temperature"][1], 1, 60)


def test_process_run_shape_validation_and_continuation(monitor):
    run = load_run()
    with pytest.raises(ValueError, match="matching"):
        monitor.process_run(run["vibration"][:2], run["current"][:1], run["temperature"][:2],
                            run["cycle"][:2], run["elapsed_seconds"][:2])
    assert len(monitor.cycles) == 0
    monitor.process_run(run["vibration"][:2], run["current"][:2], run["temperature"][:2],
                        run["cycle"][:2], run["elapsed_seconds"][:2])
    continued = monitor.process_run(run["vibration"][2:4], run["current"][2:4], run["temperature"][2:4],
                                    run["cycle"][2:4], run["elapsed_seconds"][2:4], reset=False)
    assert len(continued) == 2 and monitor.cycles.tolist() == [0, 1, 2, 3]


def test_rejects_incompatible_model_bundle(bundle):
    invalid = dict(bundle)
    invalid["feature_columns"] = list(reversed(FEATURE_COLUMNS))
    with pytest.raises(ValueError, match="schema"):
        ActuatorMonitor(invalid)
    invalid = dict(bundle)
    invalid["estimator"] = object()
    with pytest.raises(ValueError, match="classifier"):
        ActuatorMonitor(invalid)


def test_cli_final_result_and_full_output(tmp_path):
    command = [sys.executable, "-m", "pipeline", "--model", MODEL, "--archive", RUN]
    final = subprocess.run(command, check=True, capture_output=True, text=True)
    payload = json.loads(final.stdout)
    assert payload["cycle"] == 99
    assert payload["prediction"]["fault"] in FAULT_LABELS
    output = tmp_path / "run.json"
    written = subprocess.run([*command, "--output", str(output)], check=True,
                             capture_output=True, text=True)
    assert "100 inference results" in written.stdout
    full = json.loads(output.read_text())
    assert len(full["results"]) == 100
    assert full["results"][-1] == payload
    refused = subprocess.run([*command, "--output", str(output)], capture_output=True, text=True)
    assert refused.returncode != 0 and "--overwrite" in refused.stderr
