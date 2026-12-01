"""Observation-only quality heuristics for the simplified sensor simulation.

These detect missing values, range violations, and excessive estimated noise;
they cannot reliably distinguish every mechanical fault from every sensor fault.
"""
from dataclasses import dataclass
import numpy as np
from config import validate_config
from processing.features import _cycle_values
from processing.fft import compute_spectrum
from schema import SENSOR_NAMES


@dataclass(frozen=True)
class SensorQuality:
    reliability: dict
    usable: dict
    diagnostics: dict


def _raw_windows(values, name):
    array = np.asarray(values)
    if array.dtype.kind not in "iuf" or array.ndim not in (1, 2) or not array.size or array.shape[-1] < 4:
        raise ValueError(f"{name} must contain real sensor windows with at least four samples")
    return array.astype(float, copy=False)


def _temperature_values(values, count):
    array = np.asarray(values)
    if array.dtype.kind not in "iuf" or array.ndim > 1:
        raise ValueError("temperature must be real and scalar or one-dimensional")
    array = np.atleast_1d(array).astype(float, copy=False)
    if array.shape != (count,):
        raise ValueError("temperature must have one value per window")
    return array


def _penalty(estimate, limit):
    # Unity inside the tolerance; declining inverse-square reliability above it.
    return (limit / np.maximum(estimate, limit)) ** 2


def assess_reliability(vibration, current, temperature, elapsed_seconds, config, *,
                       previous_temperature=None, previous_elapsed_seconds=None):
    """Score raw observations; no simulation labels or corruption flags are inputs.

    Any nonfinite/out-of-range sample invalidates that sensor's entire window.
    Missing previous temperature is allowed as NaN; its timestamp must still be
    valid. Range/noise checks are causal and independent across snapshot windows.
    """
    config = validate_config(config)
    vibration = _raw_windows(vibration, "vibration")
    current = _raw_windows(current, "current")
    if vibration.shape != current.shape:
        raise ValueError("vibration and current must have matching window shapes")
    expected = int(config["simulation"]["sample_rate_hz"] * config["simulation"]["window_seconds"])
    if vibration.shape[-1] != expected:
        raise ValueError(f"each window must contain the configured {expected} samples")
    v, i = (x.reshape(-1, expected) for x in (vibration, current))
    count = len(v)
    temp = _temperature_values(temperature, count)
    times = _cycle_values(elapsed_seconds, "elapsed_seconds", count)
    if (times < 0).any() or (np.diff(times) <= 0).any():
        raise ValueError("elapsed_seconds must be nonnegative and strictly increasing")
    if (previous_temperature is None) != (previous_elapsed_seconds is None):
        raise ValueError("provide both previous temperature and previous elapsed seconds")
    q = config["fusion"]["reliability"]
    observations = {"vibration": v, "current": i, "temperature": temp[:, None]}
    bounds = {"vibration": q["vibration_valid_range"], "current": q["current_valid_range_a"],
              "temperature": q["temperature_valid_range_c"]}
    usable = {name: (np.isfinite(x) & (x >= bounds[name][0]) & (x <= bounds[name][1])).all(axis=-1)
              for name, x in observations.items()}
    # Placeholders are local to estimators; unusable sensors get zero reliability.
    clean_v = np.where(usable["vibration"][:, None], v, 0.0)
    clean_i = np.where(usable["current"][:, None], i, 0.0)
    s = compute_spectrum(clean_v, config["simulation"]["sample_rate_hz"], window="hann", remove_mean=True)
    band = (s.frequency_hz >= q["vibration_noise_band_hz"][0]) & (s.frequency_hz <= q["vibration_noise_band_hz"][1])
    if not band.any():
        raise ValueError("window has insufficient resolution for the vibration noise band")
    # One-sided mean-square power per interior bin is ~2*sigma²/N for white noise.
    vibration_noise = np.sqrt(s.power[:, band].mean(axis=-1) * expected / 2)
    # Second differences remove DC/slow ripple; iid noise variance is multiplied by 6.
    current_noise = np.sqrt(np.mean(np.diff(clean_i, n=2, axis=-1) ** 2, axis=-1) / 6)
    rate = np.zeros(count)
    rate_available = np.zeros(count, dtype=bool)
    rate_available[1:] = usable["temperature"][1:] & usable["temperature"][:-1]
    safe_temp = np.where(usable["temperature"], temp, 0.0)
    rate[1:] = np.where(rate_available[1:], np.abs(np.diff(safe_temp)) / np.diff(times), 0.0)
    if previous_temperature is not None:
        previous = _temperature_values(previous_temperature, 1)[0]
        previous_time = _cycle_values(previous_elapsed_seconds, "previous_elapsed_seconds", 1)[0]
        if not 0 <= previous_time < times[0]:
            raise ValueError("previous elapsed seconds must precede the first window and be nonnegative")
        rate_available[0] = bool(usable["temperature"][0] and np.isfinite(previous)
                                 and bounds["temperature"][0] <= previous <= bounds["temperature"][1])
        if rate_available[0]:
            rate[0] = abs(temp[0] - previous) / (times[0] - previous_time)
    reliability = {
        "vibration": _penalty(vibration_noise, q["vibration_noise_limit"]),
        "current": _penalty(current_noise, q["current_noise_limit_a"]),
        "temperature": _penalty(rate, q["temperature_rate_limit_c_per_second"]),
    }
    for name in SENSOR_NAMES:
        reliability[name] = np.where(usable[name], reliability[name], 0.0)
    return SensorQuality(reliability, usable, {
        "vibration_noise_estimate": np.where(usable["vibration"], vibration_noise, np.nan),
        "current_noise_estimate_a": np.where(usable["current"], current_noise, np.nan),
        "temperature_abs_rate_c_per_second": np.where(rate_available, rate, np.nan),
        "temperature_rate_available": rate_available,
    })
