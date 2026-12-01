import numpy as np
import pytest
from config import load_config, validate_config
from processing.filters import design_vibration_filter, filter_vibration
from processing.fft import compute_spectrum
from schema import FAULT_LABELS
from simulation.fault_models import generate_run


def spectrum(x, *, fs=1000, window="boxcar", remove_mean=False):
    return compute_spectrum(x, fs, window=window, remove_mean=remove_mean)


@pytest.mark.parametrize("n", [999, 1000])
@pytest.mark.parametrize("window", ["hann", "boxcar"])
def test_tone_amplitude_frequency_and_power(n, window):
    # Exact bin centering isolates normalization from spectral leakage.
    t = np.arange(n) / n
    signal = 2.5 * np.sin(2 * np.pi * 30 * t)
    s = spectrum(signal, fs=n, window=window)
    assert s.frequency_hz[np.argmax(s.amplitude)] == 30
    assert s.amplitude[30] == pytest.approx(2.5)
    assert s.power.sum() == pytest.approx(2.5**2 / 2)
    assert s.bin_width_hz == 1
    assert s.amplitude.shape == (n // 2 + 1,)


@pytest.mark.parametrize("n", [999, 1000])
def test_parseval_random_signal(n):
    x = np.random.default_rng(8).normal(size=(3, n))
    for window in ("boxcar", "hann"):
        w = np.ones(n) if window == "boxcar" else 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)
        for remove_mean in (False, True):
            centered = x - x.mean(axis=-1, keepdims=True) if remove_mean else x
            s = spectrum(x, window=window, remove_mean=remove_mean)
            np.testing.assert_allclose(s.power.sum(axis=-1), np.sum((centered * w)**2, axis=-1) / np.sum(w**2))


def test_dc_nyquist_and_zero():
    n = 1000
    x = 3 + 2 * (-1.) ** np.arange(n)
    s = spectrum(x)
    assert s.amplitude[0] == pytest.approx(3)
    assert s.amplitude[-1] == pytest.approx(2)
    assert s.power.sum() == pytest.approx(13)
    centered = spectrum(x, remove_mean=True)
    assert centered.amplitude[0] == pytest.approx(0)
    assert centered.power.sum() == pytest.approx(4)
    assert not spectrum(np.zeros(n)).power.any()


def test_hann_reduces_far_spectral_leakage():
    x = np.sin(2 * np.pi * 30.5 * np.arange(1000) / 1000)
    far = np.abs(spectrum(x).frequency_hz - 30.5) > 5
    assert spectrum(x, window="hann").power[far].sum() < spectrum(x).power[far].sum() / 100


def test_filter_rejects_drift_and_preserves_fault_bands():
    config = load_config()
    # Long probe measures settled response, excluding startup transients.
    t = np.arange(10000) / 1000
    for frequency in (1, 30, 60, 320, 490):
        x = np.sin(2 * np.pi * frequency * t)
        y = filter_vibration(x, config)
        gain = np.sqrt(np.mean(y[5000:]**2) / np.mean(x[5000:]**2))
        if frequency in (1, 490):
            assert gain < 0.05
        else:
            assert 0.95 < gain <= 1.01
    np.testing.assert_allclose(filter_vibration(np.full(1000, 5.), config), 0, atol=1e-12)
    assert design_vibration_filter(config).shape == (2, 6)


def test_batch_is_independent_and_inputs_unchanged():
    config = load_config()
    x = np.random.default_rng(3).normal(size=(3, 1000))
    original = x.copy()
    batch = filter_vibration(x, config)
    np.testing.assert_allclose(batch, np.stack([filter_vibration(row, config) for row in x]))
    s = spectrum(batch, window="hann", remove_mean=True)
    for i, row in enumerate(batch):
        np.testing.assert_allclose(s.power[i], spectrum(row, window="hann", remove_mean=True).power)
    np.testing.assert_array_equal(x, original)


@pytest.mark.parametrize("x", [[], [1, 2, 3], np.empty((0, 100)), np.zeros((2, 2, 8)),
                              [1, 2, 3, np.nan], [1, 2, 3, np.inf], [1j]*8, ["1"]*8, [True]*8])
def test_invalid_windows(x):
    with pytest.raises(ValueError):
        filter_vibration(x, load_config())
    with pytest.raises(ValueError):
        spectrum(x)


@pytest.mark.parametrize("fs", [0, -1, np.nan, np.inf, True, "1000"])
def test_invalid_sampling_rate(fs):
    with pytest.raises(ValueError):
        spectrum(np.zeros(8), fs=fs)


def test_legacy_config_gets_processing_defaults_without_mutation():
    config = load_config()
    expected = config.pop("processing")
    assert validate_config(config)["processing"] == expected
    assert "processing" not in config


def test_invalid_fft_options():
    with pytest.raises(ValueError, match="window"):
        spectrum(np.zeros(8), window="unsupported")
    with pytest.raises(ValueError, match="boolean"):
        spectrum(np.zeros(8), remove_mean=1)


@pytest.mark.parametrize("section,key,value", [
    ("vibration_filter", "order", 0), ("vibration_filter", "order", 9),
    ("vibration_filter", "order", 2.5), ("vibration_filter", "lowcut_hz", 0),
    ("vibration_filter", "highcut_hz", 500), ("vibration_filter", "highcut_hz", 4),
    ("fft", "window", "unknown"), ("fft", "remove_mean", 1),
])
def test_invalid_processing_config(section, key, value):
    config = load_config()
    config["processing"][section][key] = value
    with pytest.raises(ValueError):
        validate_config(config)


def test_fault_evidence_survives_processing():
    config = load_config()
    config["simulation"]["cycles_per_run"] = 12
    energies = {fault: [] for fault in FAULT_LABELS}
    for seed in range(4):
        for fault in FAULT_LABELS:
            run = generate_run(config, fault, "processing-test", seed)
            filtered = filter_vibration(run.vibration[-3:], config)
            s = compute_spectrum(filtered, 1000, **config["processing"]["fft"])
            shaft = run.metadata["shaft_frequency_hz"]
            masks = (abs(s.frequency_hz - shaft) < 3,
                     abs(s.frequency_hz - 2 * shaft) < 3,
                     (s.frequency_hz >= 180) & (s.frequency_hz <= 450))
            energies[fault].append([s.power[:, mask].sum(axis=-1).mean() for mask in masks])
    means = {fault: np.mean(rows, axis=0) for fault, rows in energies.items()}
    for fault, band in (("imbalance", 0), ("misalignment", 1), ("bearing_wear", 2)):
        assert means[fault][band] > 4 * means["healthy"][band]
