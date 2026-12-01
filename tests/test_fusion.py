import numpy as np
import pytest
from config import load_config, validate_config
from processing.features import FeatureBatch, extract_features
from processing.fusion import extract_and_fuse, fuse_features
from processing.reliability import assess_reliability
from schema import FEATURE_COLUMNS, SENSOR_FEATURE_COLUMNS, SENSOR_FEATURE_GROUPS, SENSOR_NAMES, FAULT_LABELS
from simulation.fault_models import generate_run


def feature_batch(count=1, **overrides):
    values = np.zeros((count, len(SENSOR_FEATURE_COLUMNS)))
    for name, value in overrides.items():
        values[:, SENSOR_FEATURE_COLUMNS.index(name)] = value
    return FeatureBatch(values, np.arange(count) * 60., np.ones(count, dtype=bool))


def reliable(count=1):
    return {name: np.ones(count) for name in SENSOR_NAMES}


@pytest.fixture
def config():
    c = load_config()
    c["simulation"].update(cycles_per_run=12, runs_per_condition=1)
    return c


def test_base_weights_normalization_and_schema(config):
    # Midpoint RMS -> vibration 0.5; severe current -> 1; normal temperature -> 0.
    features = feature_batch(vib_rms=0.25, current_rms=1.8, temperature=35)
    result = fuse_features(features, reliable(), config)
    assert result.columns == FEATURE_COLUMNS
    assert result.values.shape == (1, 11)
    np.testing.assert_array_equal(result.values[:, :-1], features.values)
    assert result.anomaly_scores["vibration"][0] == pytest.approx(0.5)
    assert result.anomaly_scores["current"][0] == 1
    assert result.anomaly_scores["temperature"][0] == 0
    for sensor in SENSOR_NAMES:
        assert result.weights[sensor][0] == config["fusion"]["base_weights"][sensor]
    assert result.fusion_score[0] == pytest.approx(0.55)
    assert result.classification_ready[0]


def test_unreliable_sensor_loses_weight_and_influence(config):
    features = feature_batch(vib_rms=0.4)
    reliabilities = reliable()
    reliabilities["vibration"][:] = 0.1
    result = fuse_features(features, reliabilities, config)
    assert result.weights["vibration"][0] == pytest.approx(0.05 / 0.55)
    assert sum(value[0] for value in result.weights.values()) == pytest.approx(1)
    assert result.fusion_score[0] == pytest.approx(0.05 / 0.55)
    reliabilities["vibration"][:] = 0
    disabled = fuse_features(features, reliabilities, config)
    assert disabled.weights["vibration"][0] == 0
    assert disabled.weights["current"][0] == pytest.approx(0.6)
    assert not disabled.classification_ready[0]


def test_clipping_bearing_energy_and_unavailable_temperature_slope(config):
    features = feature_batch(3, vib_rms=[-1, 0.1, 100], current_rms=[-1, 1.25, 100],
                             temperature=[-10, 35, 100])
    result = fuse_features(features, reliable(3), config)
    np.testing.assert_allclose(result.fusion_score, [0, 0, 1])
    bearing = fuse_features(feature_batch(high_band_energy=0.04), reliable(), config)
    assert bearing.anomaly_scores["vibration"][0] == 1
    features = feature_batch(temperature_slope=0.025)
    assert fuse_features(features, reliable(), config).anomaly_scores["temperature"][0] == 1
    features = FeatureBatch(features.values, features.elapsed_seconds, np.array([False]))
    assert fuse_features(features, reliable(), config).anomaly_scores["temperature"][0] == 0


def test_all_unreliable_is_unavailable_not_healthy(config):
    features = feature_batch(vib_rms=1)
    result = fuse_features(features, {s: np.zeros(1) for s in SENSOR_NAMES}, config)
    assert np.isnan(result.fusion_score[0])
    assert not result.fusion_available[0] and not result.classification_ready[0]
    assert all(weight[0] == 0 for weight in result.weights.values())


def test_missing_feature_disables_whole_sensor_without_mutating_input(config):
    features = feature_batch(vib_peak=np.nan, current_rms=1.8)
    original = features.values.copy()
    result = fuse_features(features, reliable(), config)
    assert result.reliability["vibration"][0] == 0
    assert np.isnan(result.anomaly_scores["vibration"][0])
    assert result.fusion_score[0] == pytest.approx(0.6)
    assert result.fusion_available[0] and not result.classification_ready[0]
    np.testing.assert_array_equal(features.values, original)


def test_disabled_base_weights_do_not_fallback_when_others_missing(config):
    config["fusion"]["base_weights"] = dict(vibration=1., current=0., temperature=0.)
    result = fuse_features(feature_batch(vib_rms=np.nan), reliable(), config)
    assert not result.fusion_available[0]


def test_clean_raw_pipeline_matches_strict_feature_extractor(config):
    run = generate_run(config, "healthy", "clean", 42)
    expected = extract_features(run.vibration, run.current, run.temperature, run.elapsed_seconds, config)
    result, quality = extract_and_fuse(run.vibration, run.current, run.temperature, run.elapsed_seconds, config)
    np.testing.assert_array_equal(result.values[:, :-1], expected.values)
    assert result.classification_ready.all()
    for sensor in SENSOR_NAMES:
        np.testing.assert_allclose(quality.reliability[sensor], 1)
        np.testing.assert_allclose(result.weights[sensor], config["fusion"]["base_weights"][sensor])


@pytest.mark.parametrize("sensor", SENSOR_NAMES)
def test_sensor_noise_reduces_its_own_weight(config, sensor):
    run = generate_run(config, "healthy", "noisy", 42)
    inputs = {s: getattr(run, s).copy() for s in SENSOR_NAMES}
    clean, _ = extract_and_fuse(**inputs, elapsed_seconds=run.elapsed_seconds, config=config)
    rng = np.random.default_rng(7)
    if sensor == "temperature":
        inputs[sensor] += 10 * (-1.) ** np.arange(len(inputs[sensor]))
    else:
        inputs[sensor] += rng.normal(0, 0.5, size=inputs[sensor].shape)
    noisy, _ = extract_and_fuse(**inputs, elapsed_seconds=run.elapsed_seconds, config=config)
    # Temperature's first observation has range checks only; no history to assess rate.
    assert np.mean(noisy.weights[sensor][1:]) < np.mean(clean.weights[sensor][1:]) / 3
    for other in SENSOR_NAMES:
        if other != sensor:
            np.testing.assert_array_equal(noisy.reliability[other], clean.reliability[other])


@pytest.mark.parametrize("sensor", SENSOR_NAMES)
def test_dropouts_preserve_surviving_features(config, sensor):
    run = generate_run(config, "imbalance", "dropout", 42)
    inputs = {s: getattr(run, s).copy() for s in SENSOR_NAMES}
    inputs[sensor][3] = np.nan
    result, quality = extract_and_fuse(**inputs, elapsed_seconds=run.elapsed_seconds, config=config)
    assert not quality.usable[sensor][3]
    assert result.weights[sensor][3] == 0
    assert result.fusion_available[3] and not result.classification_ready[3]
    assert sum(w[3] for w in result.weights.values()) == pytest.approx(1)
    for column in SENSOR_FEATURE_GROUPS[sensor]:
        assert np.isnan(result.values[3, SENSOR_FEATURE_COLUMNS.index(column)])
    if sensor == "temperature":
        assert not result.sensor_features.temperature_slope_available[4]
        assert result.values[4, SENSOR_FEATURE_COLUMNS.index("temperature_slope")] == 0
        assert result.sensor_features.temperature_slope_available[5]


def test_partial_invalid_samples_and_all_dropout(config):
    x = np.zeros((2, 1000))
    v, i = x.copy(), x.copy()
    v[0, 99] = np.inf
    v[1] = np.nan
    i[1] = np.nan
    result, _ = extract_and_fuse(v, i, [25, np.nan], [0, 60], config)
    assert result.weights["vibration"][0] == 0
    assert result.fusion_available[0]
    assert not result.fusion_available[1]
    assert np.isnan(result.values[1]).all()


def test_range_checks_and_temperature_without_history(config):
    x = np.zeros(1000)
    q = assess_reliability(x, x, 45., 0, config)
    assert q.reliability["temperature"][0] == 1  # Hot does not itself mean unreliable.
    assert not q.diagnostics["temperature_rate_available"][0]
    q = assess_reliability(x, np.full(1000, 20), 200., 0, config)
    assert q.reliability["current"][0] == q.reliability["temperature"][0] == 0


def test_chunked_reliability_and_fusion_match_batch_with_dropouts(config):
    run = generate_run(config, "bearing_wear", "chunks", 42)
    run.temperature[3] = np.nan
    run.vibration[5] = np.nan
    batch, _ = extract_and_fuse(run.vibration, run.current, run.temperature, run.elapsed_seconds, config)
    parts = []
    for k in range(12):
        history = {} if k == 0 else {"previous_temperature": run.temperature[k-1], "previous_elapsed_seconds": run.elapsed_seconds[k-1]}
        row, _ = extract_and_fuse(run.vibration[k], run.current[k], run.temperature[k], run.elapsed_seconds[k], config, **history)
        parts.append(row)
    np.testing.assert_allclose(np.concatenate([p.values for p in parts]), batch.values, equal_nan=True)
    for sensor in SENSOR_NAMES:
        np.testing.assert_allclose(np.concatenate([p.weights[sensor] for p in parts]), batch.weights[sensor])


def test_all_faults_severity_and_quality_are_separate(config):
    means = {}
    for fault in FAULT_LABELS:
        run = generate_run(config, fault, fault, 42)
        result, quality = extract_and_fuse(run.vibration, run.current, run.temperature, run.elapsed_seconds, config)
        assert result.classification_ready.all()
        assert ((result.fusion_score >= 0) & (result.fusion_score <= 1)).all()
        # Real broadband faults must not automatically invalidate vibration.
        assert quality.reliability["vibration"].min() > 0.8
        np.testing.assert_allclose(sum(result.weights.values()), 1)
        means[fault] = result.fusion_score[-3:].mean()
    for fault in FAULT_LABELS[1:]:
        assert means[fault] > means["healthy"] + 0.2


@pytest.mark.parametrize("value", [[-1], [1.1], [np.nan], [np.inf], [True], [1, 1], 1.0])
def test_invalid_supplied_reliability(config, value):
    r = reliable()
    r["vibration"] = value
    with pytest.raises(ValueError, match="reliability"):
        fuse_features(feature_batch(), r, config)


@pytest.mark.parametrize("section,key,value", [
    ("anomaly_ranges", "vib_rms", [1, 1]),
    ("anomaly_ranges", "temperature", [50, 35]),
    ("reliability", "vibration_noise_limit", 0),
    ("reliability", "vibration_noise_band_hz", [50, 160]),
    ("reliability", "temperature_valid_range_c", [150, 150]),
])
def test_invalid_fusion_settings(config, section, key, value):
    config["fusion"][section][key] = value
    with pytest.raises(ValueError):
        validate_config(config)


def test_old_config_gets_new_fusion_defaults(config):
    expected = config["fusion"].copy()
    del config["fusion"]["anomaly_ranges"]
    del config["fusion"]["reliability"]
    assert validate_config(config)["fusion"] == expected
    assert set(config["fusion"]) == {"base_weights"}
