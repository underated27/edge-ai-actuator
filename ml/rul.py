"""Causal linear degradation trend and Remaining Useful Life estimation."""
from dataclasses import dataclass

import numpy as np

from config import validate_config


@dataclass(frozen=True)
class RULAssessment:
    current_cycle: float
    current_health: float
    trend: str
    slope_health_per_cycle: float
    r_squared: float
    predicted_failure_cycle: float
    rul_cycles: float
    status: str
    samples_used: int
    available: bool


@dataclass(frozen=True)
class RULTimeline:
    cycle: np.ndarray
    health_score: np.ndarray
    trend: np.ndarray
    slope_health_per_cycle: np.ndarray
    r_squared: np.ndarray
    predicted_failure_cycle: np.ndarray
    rul_cycles: np.ndarray
    status: np.ndarray
    samples_used: np.ndarray
    available: np.ndarray


def _history(cycles, health_scores):
    x, y = np.asarray(cycles), np.asarray(health_scores)
    if x.dtype.kind not in "iuf" or y.dtype.kind not in "iuf":
        raise ValueError("cycles and health_scores must be real numeric values")
    if x.ndim != 1 or y.ndim != 1 or not len(x) or x.shape != y.shape:
        raise ValueError("cycles and health_scores must be nonempty matching one-dimensional arrays")
    x, y = x.astype(np.float64, copy=False), y.astype(np.float64, copy=False)
    if not np.isfinite(x).all() or (x < 0).any() or (np.diff(x) <= 0).any():
        raise ValueError("cycles must be finite, nonnegative, and strictly increasing")
    finite = np.isfinite(y)
    if np.isinf(y).any() or ((y[finite] < 0) | (y[finite] > 100)).any():
        raise ValueError("health scores must be NaN or finite values in [0, 100]")
    return x, y


def _result(current_cycle, current_health, trend, status, samples_used,
            slope=np.nan, r_squared=np.nan, predicted=np.nan, rul=np.nan):
    return RULAssessment(
        float(current_cycle), float(current_health), trend, float(slope),
        float(r_squared), float(predicted), float(rul), status,
        int(samples_used), status in ("AVAILABLE", "ALREADY_FAILED"),
    )


def _estimate(cycles, health, settings):
    current_cycle, current_health = cycles[-1], health[-1]
    start = max(0, len(cycles) - settings["history_samples"])
    x, y = cycles[start:], health[start:]
    valid = np.isfinite(y)
    samples_used = int(valid.sum())
    if not np.isfinite(current_health):
        return _result(current_cycle, current_health, "UNAVAILABLE",
                       "CURRENT_HEALTH_UNAVAILABLE", samples_used)
    if current_health <= settings["failure_health"]:
        return _result(current_cycle, current_health, "FAILED", "ALREADY_FAILED",
                       samples_used, predicted=current_cycle, rul=0.0)
    if samples_used < settings["minimum_samples"]:
        return _result(current_cycle, current_health, "UNAVAILABLE",
                       "INSUFFICIENT_DATA", samples_used)
    x, y = x[valid], y[valid]
    centered_x = x - x.mean()
    denominator = np.dot(centered_x, centered_x)
    if denominator <= 0 or not np.isfinite(denominator):
        return _result(current_cycle, current_health, "UNAVAILABLE",
                       "INSUFFICIENT_DATA", samples_used)
    centered_y = y - y.mean()
    slope = np.dot(centered_x, centered_y) / denominator
    fitted = y.mean() + slope * centered_x
    residual = np.dot(y - fitted, y - fitted)
    total = np.dot(centered_y, centered_y)
    r_squared = 1.0 if total == 0 else max(0.0, min(1.0, 1.0 - residual / total))
    rate = settings["minimum_degradation_per_cycle"]
    tolerance = max(1e-12, rate * 1e-12)
    if slope > rate + tolerance:
        return _result(current_cycle, current_health, "IMPROVING",
                       "IMPROVING_TREND", samples_used, slope, r_squared)
    if slope >= -rate - tolerance:
        return _result(current_cycle, current_health, "FLAT", "FLAT_TREND",
                       samples_used, slope, r_squared)
    if r_squared < settings["minimum_r_squared"]:
        return _result(current_cycle, current_health, "DEGRADING",
                       "LOW_CONFIDENCE", samples_used, slope, r_squared)
    # Centered form avoids a large absolute intercept for high cycle numbers.
    predicted = x.mean() + (settings["failure_health"] - y.mean()) / slope
    rul = predicted - current_cycle
    if not np.isfinite(predicted) or rul <= 0:
        return _result(current_cycle, current_health, "DEGRADING",
                       "FAILURE_PREDICTED_IN_PAST", samples_used, slope, r_squared)
    return _result(current_cycle, current_health, "DEGRADING", "AVAILABLE",
                   samples_used, slope, r_squared, predicted, rul)


def estimate_rul(cycles, health_scores, config):
    """Estimate RUL at the latest cycle from a causal recent-health window.

    The latest configured number of chronological entries defines the window; NaN
    health values inside it are omitted. A NaN at the current cycle always returns
    unavailable instead of reusing a stale estimate. Current health at/below the
    failure threshold returns zero RUL without requiring trend history.
    """
    config = validate_config(config)
    cycles, health = _history(cycles, health_scores)
    return _estimate(cycles, health, config["rul"])


def estimate_rul_timeline(cycles, health_scores, config):
    """Return an assessment for every cycle using only that cycle and its past."""
    config = validate_config(config)
    cycles, health = _history(cycles, health_scores)
    results = [_estimate(cycles[:index + 1], health[:index + 1], config["rul"])
               for index in range(len(cycles))]
    return RULTimeline(
        cycle=cycles.copy(), health_score=health.copy(),
        trend=np.asarray([r.trend for r in results]),
        slope_health_per_cycle=np.asarray([r.slope_health_per_cycle for r in results]),
        r_squared=np.asarray([r.r_squared for r in results]),
        predicted_failure_cycle=np.asarray([r.predicted_failure_cycle for r in results]),
        rul_cycles=np.asarray([r.rul_cycles for r in results]),
        status=np.asarray([r.status for r in results]),
        samples_used=np.asarray([r.samples_used for r in results], dtype=np.int64),
        available=np.asarray([r.available for r in results], dtype=bool),
    )
