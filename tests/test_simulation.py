import numpy as np
import pytest
from config import load_config, validate_config
from schema import FAULT_LABELS, FEATURE_COLUMNS
from simulation.fault_models import generate_run


@pytest.fixture
def config():
    c = load_config()
    c["simulation"].update(cycles_per_run=12, runs_per_condition=1)
    return c


def test_canonical_schema():
    assert FAULT_LABELS == ("healthy", "bearing_wear", "imbalance", "misalignment")
    assert len(FEATURE_COLUMNS) == len(set(FEATURE_COLUMNS)) == 11
    assert FEATURE_COLUMNS[-1] == "fusion_score"


@pytest.mark.parametrize("fault", FAULT_LABELS)
def test_shapes_timing_severity_and_repeatability(config, fault):
    a = generate_run(config, fault, "run", 42)
    b = generate_run(config, fault, "run", 42)
    assert a.vibration.shape == a.current.shape == (12, 1000)
    assert a.temperature.shape == (12,)
    np.testing.assert_array_equal(a.elapsed_seconds, np.arange(12) * 60)
    np.testing.assert_array_equal(a.cycle, np.arange(12))
    for name in ("vibration", "current", "temperature", "severity"):
        assert np.isfinite(getattr(a, name)).all()
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name))
    assert a.metadata == b.metadata
    assert np.all(np.diff(a.severity) >= 0)
    assert a.severity[0] == 0
    assert a.severity[-1] == (0 if fault == "healthy" else 1)
    other = generate_run(config, fault, "other", 43)
    assert not np.array_equal(a.vibration, other.vibration)


def test_zero_severity_has_no_label_signal(config):
    runs = [generate_run(config, fault, "run", 12) for fault in FAULT_LABELS]
    for run in runs[1:]:
        for name in ("vibration", "current", "temperature"):
            np.testing.assert_array_equal(getattr(run, name)[0], getattr(runs[0], name)[0])


@pytest.mark.parametrize("section,key,value", [
    ("simulation", "sample_rate_hz", 100),
    ("simulation", "cycles_per_run", 1),
    ("simulation", "cycles_per_run", 2.5),
    ("simulation", "seed", -1),
    ("simulation", "seed", True),
    ("simulation", "window_seconds", 0.0015),
    ("simulation", "cycle_interval_seconds", 0.5),
    ("simulation", "severity_exponent", 0),
    ("signals", "thermal_time_constant_seconds", 0),
    ("signals", "load_range", [2, 1]),
    ("signals", "shaft_frequency_hz", float("nan")),
    ("corruption", "noise_probability", 1.1),
    ("corruption", "noise_multiplier", 0.5),
    ("risk", "medium_health_min", 80),
    ("rul", "history_samples", 1),
    ("model", "max_depth", 0),
])
def test_invalid_config(config, section, key, value):
    config[section][key] = value
    with pytest.raises(ValueError):
        validate_config(config)


def test_strict_keys_and_defensive_copy(config):
    result = validate_config(config)
    result["simulation"]["seed"] = 0
    assert config["simulation"]["seed"] == 42
    config["typo"] = 1
    with pytest.raises(ValueError):
        validate_config(config)


def test_corruption(config):
    clean = generate_run(config, "healthy", "run", 42)
    config["corruption"]["noise_probability"] = 1
    noisy = generate_run(config, "healthy", "run", 42)
    for name in ("vibration", "current", "temperature"):
        assert np.std(getattr(noisy, name) - getattr(clean, name)) > 0
        assert noisy.metadata["corruption"][name]["noisy_cycles"] == list(range(12))
    config["corruption"]["dropout_probability"] = 1
    dropped = generate_run(config, "healthy", "run", 42)
    assert np.isnan(dropped.vibration).all()
    assert np.isnan(dropped.current).all()
    assert np.isnan(dropped.temperature).all()


def test_sensor_selective_dropout_preserves_other_values(config):
    clean = generate_run(config, "imbalance", "run", 5)
    config["corruption"]["dropout_probability"] = 0.4
    damaged = generate_run(config, "imbalance", "run", 5)
    for name in ("vibration", "current", "temperature"):
        array = getattr(damaged, name)
        mask = np.isfinite(array)
        assert mask.any() and not mask.all()
        np.testing.assert_array_equal(array[mask], getattr(clean, name)[mask])


def test_aggregate_fault_spectra(config):
    # Aggregate independent seeds; test intended phenomena, not perfect separation.
    energy = {fault: [] for fault in FAULT_LABELS}
    for seed in range(6):
        for fault in FAULT_LABELS:
            run = generate_run(config, fault, "spectral", seed)
            spectrum = abs(np.fft.rfft(run.vibration[-3:], axis=1)) ** 2 / 1000**2
            freq = np.fft.rfftfreq(1000, 0.001)
            shaft = run.metadata["shaft_frequency_hz"]
            energy[fault].append([spectrum[:, abs(freq - shaft) < 3].sum(axis=1).mean(),
                                  spectrum[:, abs(freq - 2 * shaft) < 3].sum(axis=1).mean(),
                                  spectrum[:, freq >= 180].sum(axis=1).mean()])
    means = {k: np.mean(v, axis=0) for k, v in energy.items()}
    assert means["imbalance"][0] > 4 * means["healthy"][0]
    assert means["misalignment"][1] > 4 * means["healthy"][1]
    assert means["bearing_wear"][2] > 4 * means["healthy"][2]


def test_temperature_lag(config):
    config["signals"]["temperature_noise_std_c"] = 0
    run = generate_run(config, "bearing_wear", "thermal", 1)
    p = config["signals"]
    alpha = -np.expm1(-60 / p["thermal_time_constant_seconds"])
    targets = run.metadata["ambient_c"] + run.metadata["load"] * (p["temperature_rise_c"] + 13 * run.severity[:-1])
    np.testing.assert_allclose(run.temperature[1:], run.temperature[:-1] + alpha * (targets - run.temperature[:-1]))
    assert run.temperature[-1] > run.temperature[0]
