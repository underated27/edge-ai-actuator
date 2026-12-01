"""Independent sensor features with causal temperature history and a shared schema.

No labels, severity, latent simulation parameters, or corruption annotations enter
these functions. Raw dropout NaNs are rejected, as in filtering/FFT. Use the
extract_and_fuse wrapper for quality assessment and sensor dropout handling.
"""
from dataclasses import dataclass
import numpy as np
from config import validate_config
from processing._validation import sensor_windows
from processing.filters import filter_vibration
from processing.fft import compute_spectrum
from schema import SENSOR_FEATURE_COLUMNS


@dataclass(frozen=True)
class FeatureBatch:
    """Always one row per window, including a single-window call.

    Temperature history availability is metadata, not a classifier input. A zero
    slope with a false flag means unavailable history, not observed constant heat.
    """
    values: np.ndarray
    elapsed_seconds: np.ndarray
    temperature_slope_available: np.ndarray

    @property
    def columns(self):
        return SENSOR_FEATURE_COLUMNS


def vibration_features(filtered_vibration, config):
    """Extract six features from already-filtered, untapered vibration.

    Returns a dictionary of one-dimensional arrays (one entry per window).
    Band energies are sums of mean-square FFT power, in input units squared.
    Dominant frequency is the largest-power bin inside the filter passband; ties
    select the lowest frequency. No peak interpolation is applied.
    """
    config = validate_config(config)
    samples = sensor_windows(filtered_vibration)
    rows = samples.reshape(-1, samples.shape[-1])
    p = config["processing"]
    limits = p["vibration_filter"]
    settings = p["features"]
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            spectrum = compute_spectrum(rows, config["simulation"]["sample_rate_hz"], **p["fft"])
            f = spectrum.frequency_hz
            low = (f >= limits["lowcut_hz"]) & (f < settings["band_split_hz"])
            high = (f >= settings["band_split_hz"]) & (f <= limits["highcut_hz"])
            if not low.any() or not high.any():
                raise ValueError("window has insufficient frequency resolution for the configured bands")
            rms = np.sqrt(np.mean(rows ** 2, axis=-1))
            peak = np.max(np.abs(rows), axis=-1)
            active = rms > settings["vibration_rms_floor"]
            crest = np.divide(peak, rms, out=np.zeros_like(rms), where=active)
            in_band = low | high
            power = spectrum.power[:, in_band]
            dominant = f[in_band][np.argmax(power, axis=-1)]
            dominant = np.where(active & (power.max(axis=-1) > 0), dominant, 0.0)
            features = {
                "vib_rms": rms,
                "vib_peak": peak,
                "crest_factor": crest,
                "dominant_frequency": dominant,
                "low_band_energy": spectrum.power[:, low].sum(axis=-1),
                "high_band_energy": spectrum.power[:, high].sum(axis=-1),
            }
    except FloatingPointError as error:
        raise ValueError("vibration magnitude exceeds numerical processing limits") from error
    if not all(np.isfinite(value).all() for value in features.values()):
        raise ValueError("vibration features must be finite")
    return features


def _cycle_values(value, name, count):
    array = np.asarray(value)
    if array.dtype.kind not in "iuf" or array.ndim > 1:
        raise ValueError(f"{name} must be a real scalar or one-dimensional array")
    array = np.atleast_1d(array).astype(np.float64, copy=False)
    if array.shape != (count,) or not np.isfinite(array).all():
        raise ValueError(f"{name} must contain one finite value per window")
    return array


def extract_features(vibration, current, temperature, elapsed_seconds, config, *,
                     previous_temperature=None, previous_elapsed_seconds=None):
    """Process one run (or a chronological chunk of it) from raw sensor inputs.

    Vibration/current accept matching 1D or 2D arrays, with the configured samples
    per window. Temperature and elapsed seconds require one value per window.
    Slopes use actual positive time differences, in degrees Celsius per second.
    For a new run, omit both previous values: the initial slope is zero/unavailable.
    To continue a chunk, pass the preceding temperature and its timestamp together.
    Never concatenate different runs or carry previous history between runs.
    """
    config = validate_config(config)
    vibration = sensor_windows(vibration)
    current = sensor_windows(current)
    if vibration.shape != current.shape:
        raise ValueError("vibration and current must have matching window shapes")
    expected = int(config["simulation"]["sample_rate_hz"] * config["simulation"]["window_seconds"])
    if vibration.shape[-1] != expected:
        raise ValueError(f"each window must contain the configured {expected} samples")
    rows = vibration.reshape(-1, expected)
    current_rows = current.reshape(-1, expected)
    count = rows.shape[0]
    temperature = _cycle_values(temperature, "temperature", count)
    times = _cycle_values(elapsed_seconds, "elapsed_seconds", count)
    if (times < 0).any() or (np.diff(times) <= 0).any():
        raise ValueError("elapsed_seconds must be nonnegative and strictly increasing")
    if (previous_temperature is None) != (previous_elapsed_seconds is None):
        raise ValueError("provide both previous temperature and previous elapsed seconds")
    previous = None
    if previous_temperature is not None:
        previous = _cycle_values(previous_temperature, "previous_temperature", 1)[0]
        previous_time = _cycle_values(previous_elapsed_seconds, "previous_elapsed_seconds", 1)[0]
        if not 0 <= previous_time < times[0]:
            raise ValueError("previous elapsed seconds must be nonnegative and before the first window")
    slopes = np.zeros(count)
    available = np.ones(count, dtype=bool)
    available[0] = previous is not None
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            slopes[1:] = np.diff(temperature) / np.diff(times)
            if previous is not None:
                slopes[0] = (temperature[0] - previous) / (times[0] - previous_time)
            features = vibration_features(filter_vibration(rows, config), config)
            features.update(
                current_rms=np.sqrt(np.mean(current_rows ** 2, axis=-1)),
                current_mean=np.mean(current_rows, axis=-1),
                temperature=temperature,
                temperature_slope=slopes,
            )
            values = np.column_stack([features[name] for name in SENSOR_FEATURE_COLUMNS])
    except FloatingPointError as error:
        raise ValueError("sensor values exceed numerical feature limits") from error
    if not np.isfinite(values).all():
        raise ValueError("sensor features must be finite")
    return FeatureBatch(values, times.copy(), available)
