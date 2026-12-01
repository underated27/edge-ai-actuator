import numpy as np
import pytest
from config import load_config, validate_config
from processing.features import extract_features, vibration_features
from schema import FEATURE_COLUMNS, SENSOR_FEATURE_COLUMNS, FAULT_LABELS
from simulation.fault_models import generate_run


@pytest.fixture
def config():
    return load_config()


def test_known_vibration_values(config):
    config["processing"]["fft"]["window"] = "boxcar"
    t = np.arange(1000) / 1000
    x = 2 * np.sin(2 * np.pi * 30 * t)
    features = vibration_features(x, config)
    assert features["vib_rms"][0] == pytest.approx(np.sqrt(2))
    assert features["vib_peak"][0] == pytest.approx(2)
    assert features["crest_factor"][0] == pytest.approx(np.sqrt(2))
    assert features["dominant_frequency"][0] == 30
    assert features["low_band_energy"][0] == pytest.approx(2)
    assert features["high_band_energy"][0] == pytest.approx(0, abs=1e-25)


def test_multitone_band_energy_and_peak(config):
    config["processing"]["fft"]["window"] = "boxcar"
    t = np.arange(1000) / 1000
    x = 2 * np.sin(2 * np.pi * 30 * t) + 3 * np.sin(2 * np.pi * 320 * t)
    features = vibration_features(x, config)
    assert features["vib_rms"][0] == pytest.approx(np.sqrt(6.5))
    assert features["dominant_frequency"][0] == 320
    assert features["low_band_energy"][0] == pytest.approx(2)
    assert features["high_band_energy"][0] == pytest.approx(4.5)


@pytest.mark.parametrize("frequency,low,high,dominant", [
    (5, 0.5, 0, 5), (179, 0.5, 0, 179), (180, 0, 0.5, 180),
    (450, 0, 0.5, 450),
])
def test_band_boundaries(config, frequency, low, high, dominant):
    config["processing"]["fft"]["window"] = "boxcar"
    x = np.sin(2 * np.pi * frequency * np.arange(1000) / 1000)
    features = vibration_features(x, config)
    assert features["low_band_energy"][0] == pytest.approx(low, rel=1e-12, abs=1e-20)
    assert features["high_band_energy"][0] == pytest.approx(high, rel=1e-12, abs=1e-20)
    assert features["dominant_frequency"][0] == dominant


def test_out_of_band_and_dc_do_not_dominate(config):
    config["processing"]["fft"].update(window="boxcar", remove_mean=False)
    t = np.arange(1000) / 1000
    # Low-level 30 Hz should win over stronger DC and rejected 490 Hz content.
    x = 20 + np.sin(2 * np.pi * 30 * t) + 10 * np.sin(2 * np.pi * 490 * t)
    f = vibration_features(x, config)
    assert f["dominant_frequency"][0] == 30
    assert f["low_band_energy"][0] == pytest.approx(0.5)
    assert f["high_band_energy"][0] == pytest.approx(0, abs=1e-20)


def test_hann_does_not_change_time_domain_rms_or_peak(config):
    x = np.random.default_rng(4).normal(size=1000)
    f = vibration_features(x, config)
    assert f["vib_rms"][0] == pytest.approx(np.sqrt(np.mean(x*x)))
    assert f["vib_peak"][0] == pytest.approx(np.max(abs(x)))


def test_zero_and_tiny_vibration(config):
    for x in (np.zeros(1000), np.full(1000, 1e-15)):
        f = vibration_features(x, config)
        assert f["crest_factor"][0] == 0
        assert f["dominant_frequency"][0] == 0
        assert all(np.isfinite(v).all() for v in f.values())
    f = vibration_features(np.zeros(1000), config)
    assert all(v[0] == 0 for v in f.values())


def test_single_window_schema_and_current(config):
    t = np.arange(1000) / 1000
    current = 2 + 0.5 * np.sin(2 * np.pi * 30 * t)
    result = extract_features(np.zeros(1000), current, 25, 0, config)
    assert result.columns == SENSOR_FEATURE_COLUMNS == FEATURE_COLUMNS[:-1]
    assert "fusion_score" not in result.columns
    assert result.values.shape == (1, 10)
    expected = np.zeros(10)
    expected[6:] = [np.sqrt(4 + 0.5**2 / 2), 2, 25, 0]
    np.testing.assert_allclose(result.values[0], expected)
    np.testing.assert_array_equal(result.temperature_slope_available, [False])


def test_slopes_use_actual_elapsed_time_and_reset(config):
    x = np.zeros((4, 1000))
    result = extract_features(x, x, [20, 26, 23, 23], [0, 60, 180, 200], config)
    slope = result.values[:, result.columns.index("temperature_slope")]
    np.testing.assert_allclose(slope, [0, 0.1, -0.025, 0])
    np.testing.assert_array_equal(result.temperature_slope_available, [False, True, True, True])
    reset = extract_features(x[0], x[0], 40, 0, config)
    assert reset.values[0, -1] == 0
    assert not reset.temperature_slope_available[0]


def test_chunk_and_single_window_stream_match_full_batch(config):
    config["simulation"]["cycles_per_run"] = 6
    run = generate_run(config, "misalignment", "features", 42)
    originals = [array.copy() for array in (run.vibration, run.current, run.temperature, run.elapsed_seconds)]
    batch = extract_features(run.vibration, run.current, run.temperature, run.elapsed_seconds, config)
    parts = []
    for i in range(6):
        kwargs = {} if i == 0 else {
            "previous_temperature": run.temperature[i-1],
            "previous_elapsed_seconds": run.elapsed_seconds[i-1],
        }
        part = extract_features(run.vibration[i], run.current[i], run.temperature[i], run.elapsed_seconds[i], config, **kwargs)
        parts.append(part)
    np.testing.assert_allclose(np.concatenate([part.values for part in parts]), batch.values)
    np.testing.assert_array_equal(np.concatenate([part.temperature_slope_available for part in parts]), batch.temperature_slope_available)
    chunk = extract_features(run.vibration[3:], run.current[3:], run.temperature[3:], run.elapsed_seconds[3:], config,
                             previous_temperature=run.temperature[2], previous_elapsed_seconds=run.elapsed_seconds[2])
    np.testing.assert_allclose(chunk.values, batch.values[3:])
    for original, array in zip(originals, (run.vibration, run.current, run.temperature, run.elapsed_seconds)):
        np.testing.assert_array_equal(array, original)


def test_temperature_features_do_not_use_future_samples(config):
    x = np.zeros((3, 1000))
    before = extract_features(x, x, [20, 21, 22], [0, 60, 120], config)
    after = extract_features(x, x, [20, 21, 200], [0, 60, 120], config)
    np.testing.assert_array_equal(before.values[:2], after.values[:2])


@pytest.mark.parametrize("field,value", [
    ("vibration", np.zeros((2, 1000))), ("current", np.zeros(999)),
    ("vibration", np.full(1000, np.nan)), ("current", np.full(1000, np.inf)),
    ("temperature", np.nan), ("temperature", [20, 21]), ("temperature", True),
    ("elapsed_seconds", -1), ("elapsed_seconds", np.inf),
    ("previous_temperature", 20), ("previous_elapsed_seconds", 0),
])
def test_bad_inputs(config, field, value):
    kwargs = dict(vibration=np.zeros(1000), current=np.zeros(1000), temperature=20, elapsed_seconds=60, config=config)
    kwargs[field] = value
    with pytest.raises(ValueError):
        extract_features(**kwargs)


@pytest.mark.parametrize("times", [[0, 0], [60, 0]])
def test_duplicate_or_reversed_timestamps(config, times):
    x = np.zeros((2, 1000))
    with pytest.raises(ValueError, match="strictly increasing"):
        extract_features(x, x, [20, 21], times, config)


@pytest.mark.parametrize("previous_time", [-1, 60, 61])
def test_bad_previous_timestamp(config, previous_time):
    x = np.zeros(1000)
    with pytest.raises(ValueError, match="before the first"):
        extract_features(x, x, 21, 60, config, previous_temperature=20, previous_elapsed_seconds=previous_time)


def test_overflow_and_insufficient_resolution_fail_explicitly(config):
    with pytest.raises(ValueError, match="numerical"):
        extract_features(np.zeros(1000), np.full(1000, 1e300), 25, 0, config)
    with pytest.raises(ValueError, match="resolution"):
        vibration_features(np.zeros(4), config)
    with pytest.raises(ValueError, match="configured"):
        extract_features(np.zeros(500), np.zeros(500), 25, 0, config)


@pytest.mark.parametrize("key,value", [("band_split_hz", 5), ("band_split_hz", 450),
                                     ("band_split_hz", np.nan), ("vibration_rms_floor", 0)])
def test_invalid_feature_config(config, key, value):
    config["processing"]["features"][key] = value
    with pytest.raises(ValueError):
        validate_config(config)


def test_previous_increment_config_compatibility(config):
    expected = config["processing"].pop("features")
    assert validate_config(config)["processing"]["features"] == expected
    assert "features" not in config["processing"]


def test_all_faults_and_zero_severity(config):
    config["simulation"]["cycles_per_run"] = 12
    first_rows = []
    for fault in FAULT_LABELS:
        run = generate_run(config, fault, fault, 42)
        result = extract_features(run.vibration, run.current, run.temperature, run.elapsed_seconds, config)
        assert result.values.shape == (12, 10)
        assert np.isfinite(result.values).all()
        first_rows.append(result.values[0])
    for row in first_rows[1:]:
        np.testing.assert_array_equal(row, first_rows[0])
