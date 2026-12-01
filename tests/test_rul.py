import numpy as np
import pytest

from config import load_config, validate_config
from ml.health import assess_feature_matrix
from ml.rul import estimate_rul, estimate_rul_timeline
from processing.build_dataset import load_feature_dataset
from schema import DEGRADATION_TRENDS, FAULT_LABELS, RUL_STATUSES


@pytest.fixture
def config():
    return load_config()


def test_exact_linear_degradation(config):
    cycles = np.arange(15)
    health = 100 - 2 * cycles
    result = estimate_rul(cycles, health, config)
    assert result.status == "AVAILABLE"
    assert result.available
    assert result.trend == "DEGRADING"
    assert result.samples_used == 15
    assert result.current_cycle == 14
    assert result.current_health == 72
    assert result.slope_health_per_cycle == pytest.approx(-2)
    assert result.r_squared == pytest.approx(1)
    assert result.predicted_failure_cycle == pytest.approx(40)
    assert result.rul_cycles == pytest.approx(26)


def test_irregular_cycles_use_cycle_coordinates(config):
    cycles = np.array([0, 2, 5, 9, 14])
    health = 90 - 2 * cycles
    result = estimate_rul(cycles, health, config)
    assert result.predicted_failure_cycle == pytest.approx(35)
    assert result.rul_cycles == pytest.approx(21)
    assert result.slope_health_per_cycle == pytest.approx(-2)


def test_latest_window_only(config):
    cycles = np.arange(30)
    recent = 90 - np.arange(15)
    a = np.concatenate([np.full(15, 100.), recent])
    b = np.concatenate([np.linspace(0, 100, 15), recent])
    first = estimate_rul(cycles, a, config)
    second = estimate_rul(cycles, b, config)
    assert first == second
    assert first.samples_used == config["rul"]["history_samples"]


def test_missing_values_inside_window_are_omitted(config):
    cycles = np.arange(8)
    health = 100 - 3 * cycles.astype(float)
    health[[1, 4]] = np.nan
    result = estimate_rul(cycles, health, config)
    assert result.status == "AVAILABLE"
    assert result.samples_used == 6
    assert result.slope_health_per_cycle == pytest.approx(-3)
    assert result.predicted_failure_cycle == pytest.approx(80 / 3)


def test_current_unavailable_does_not_reuse_stale_rul(config):
    result = estimate_rul(np.arange(8), [100, 95, 90, 85, 80, 75, 70, np.nan], config)
    assert result.status == "CURRENT_HEALTH_UNAVAILABLE"
    assert result.trend == "UNAVAILABLE"
    assert not result.available
    assert np.isnan(result.rul_cycles)


def test_insufficient_data(config):
    result = estimate_rul([0, 1, 2, 3], [100, 95, 90, 85], config)
    assert result.status == "INSUFFICIENT_DATA"
    assert result.samples_used == 4
    assert not result.available
    assert np.isnan(result.slope_health_per_cycle)


def test_already_failed_precedes_history_requirement(config):
    result = estimate_rul([12], [20], config)
    assert result.status == "ALREADY_FAILED"
    assert result.trend == "FAILED"
    assert result.available
    assert result.rul_cycles == 0
    assert result.predicted_failure_cycle == 12
    assert result.samples_used == 1


@pytest.mark.parametrize("slope,status,trend", [
    (0.0, "FLAT_TREND", "FLAT"),
    (0.05, "FLAT_TREND", "FLAT"),
    (-0.05, "FLAT_TREND", "FLAT"),
    (0.051, "IMPROVING_TREND", "IMPROVING"),
])
def test_flat_and_improving_trends(config, slope, status, trend):
    cycles = np.arange(8)
    result = estimate_rul(cycles, 60 + slope * cycles, config)
    assert result.status == status
    assert result.trend == trend
    assert not result.available
    assert np.isnan(result.rul_cycles)


def test_low_confidence_degradation(config):
    config["rul"]["minimum_r_squared"] = 0.9
    result = estimate_rul(np.arange(8), [90, 55, 88, 50, 84, 47, 80, 43], config)
    assert result.slope_health_per_cycle < -config["rul"]["minimum_degradation_per_cycle"]
    assert result.r_squared < 0.9
    assert result.status == "LOW_CONFIDENCE"
    assert result.trend == "DEGRADING"
    assert not result.available and np.isnan(result.predicted_failure_cycle)


def test_negative_or_zero_rul_is_unavailable(config):
    config["rul"]["minimum_r_squared"] = 0
    result = estimate_rul(np.arange(5), [100, 0, 0, 0, 21], config)
    assert result.current_health > config["rul"]["failure_health"]
    assert result.slope_health_per_cycle < 0
    assert result.status == "FAILURE_PREDICTED_IN_PAST"
    assert not result.available
    assert np.isnan(result.predicted_failure_cycle)
    assert np.isnan(result.rul_cycles)


def test_timeline_is_causal_and_matches_point_estimates(config):
    cycles = np.arange(20)
    health = 100 - 2 * cycles.astype(float)
    timeline = estimate_rul_timeline(cycles, health, config)
    assert timeline.cycle.shape == timeline.status.shape == timeline.rul_cycles.shape == (20,)
    assert (timeline.status[:4] == "INSUFFICIENT_DATA").all()
    assert (timeline.status[4:] == "AVAILABLE").all()
    for index in range(20):
        point = estimate_rul(cycles[:index + 1], health[:index + 1], config)
        assert timeline.status[index] == point.status
        assert timeline.available[index] == point.available
        np.testing.assert_allclose(timeline.rul_cycles[index], point.rul_cycles, equal_nan=True)
    changed = health.copy()
    changed[10:] = 21
    alternate = estimate_rul_timeline(cycles, changed, config)
    np.testing.assert_array_equal(timeline.status[:10], alternate.status[:10])
    np.testing.assert_allclose(timeline.rul_cycles[:10], alternate.rul_cycles[:10], equal_nan=True)


def test_timeline_failed_values_remain_zero(config):
    cycles = np.arange(50)
    timeline = estimate_rul_timeline(cycles, 100 - 2 * cycles, config)
    failed = cycles >= 40
    assert (timeline.status[failed] == "ALREADY_FAILED").all()
    assert (timeline.trend[failed] == "FAILED").all()
    assert (timeline.rul_cycles[failed] == 0).all()


@pytest.mark.parametrize("cycles,health", [
    ([], []), ([0, 1], [90]), ([0, 0], [90, 80]), ([1, 0], [90, 80]),
    ([-1, 0], [90, 80]), ([0, np.nan], [90, 80]), ([0, np.inf], [90, 80]),
    ([0, 1], [-1, 80]), ([0, 1], [101, 80]), ([0, 1], [90, np.inf]),
    ([True, False], [90, 80]), ([0, 1], [True, False]),
    ([0, 1], ["90", "80"]), ([[0, 1]], [[90, 80]]),
])
def test_invalid_histories(config, cycles, health):
    with pytest.raises(ValueError):
        estimate_rul(cycles, health, config)


@pytest.mark.parametrize("key,value", [
    ("history_samples", 4), ("minimum_samples", 1),
    ("minimum_samples", 16), ("minimum_samples", 5.5),
    ("minimum_degradation_per_cycle", 0),
    ("minimum_r_squared", -0.1), ("minimum_r_squared", 1.1),
])
def test_invalid_rul_config(config, key, value):
    config["rul"][key] = value
    with pytest.raises(ValueError):
        validate_config(config)


def test_previous_rul_config_gets_new_defaults():
    config = load_config()
    defaults = {name: config["rul"].pop(name) for name in
                ("minimum_samples", "minimum_degradation_per_cycle", "minimum_r_squared")}
    result = validate_config(config)
    for name, value in defaults.items():
        assert result["rul"][name] == value
    assert set(config["rul"]) == {"history_samples", "failure_health"}


def test_default_dataset_runs_produce_valid_timelines():
    dataset = load_feature_dataset("data/processed/default")
    config = validate_config(dataset.manifest["config"])
    health = assess_feature_matrix(dataset.X, config).health_score
    final_statuses = {fault: [] for fault in FAULT_LABELS}
    for run in dataset.manifest["runs"]:
        rows = slice(run["row_start"], run["row_stop"])
        timeline = estimate_rul_timeline(dataset.arrays["cycle"][rows], health[rows], config)
        assert len(timeline.cycle) == 100
        assert set(timeline.status).issubset(set(RUL_STATUSES))
        assert set(timeline.trend).issubset(set(DEGRADATION_TRENDS))
        assert np.isfinite(timeline.rul_cycles[timeline.available]).all()
        assert (timeline.rul_cycles[timeline.available] >= 0).all()
        final_statuses[run["fault"]].append(timeline.status[-1])
    assert set(final_statuses["healthy"]).issubset({"FLAT_TREND", "IMPROVING_TREND", "LOW_CONFIDENCE"})
    assert any(status in ("AVAILABLE", "ALREADY_FAILED")
               for fault in FAULT_LABELS[1:] for status in final_statuses[fault])
