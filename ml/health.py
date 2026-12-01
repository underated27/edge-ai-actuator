"""Classifier-independent health score and configurable risk categorization."""
from dataclasses import dataclass

import numpy as np

from config import validate_config
from schema import FEATURE_COLUMNS, RISK_LEVELS, UNAVAILABLE_RISK


@dataclass(frozen=True)
class HealthAssessment:
    """One-dimensional health outputs, with one entry per fusion score."""

    health_score: np.ndarray
    risk: np.ndarray
    available: np.ndarray


def _scores(values, name):
    array = np.asarray(values)
    if array.dtype.kind not in "iuf" or array.ndim > 1:
        raise ValueError(f"{name} must be a real scalar or one-dimensional array")
    array = np.atleast_1d(array).astype(np.float64, copy=False)
    if not len(array) or np.isinf(array).any():
        raise ValueError(f"{name} must be nonempty and cannot contain infinity")
    return array


def calculate_health_score(fusion_score):
    """Return `clip(100 * (1 - fusion_score), 0, 100)`.

    NaN means fusion is unavailable and remains NaN. Finite values outside [0, 1]
    are clipped by the health formula, which also makes the embedded behavior safe
    against minor numerical overshoot.
    """
    fusion = _scores(fusion_score, "fusion_score")
    return np.where(np.isnan(fusion), np.nan,
                    np.clip(100.0 * (1.0 - fusion), 0.0, 100.0))


def classify_risk(health_score, config):
    """Map valid [0, 100] health values to LOW, MEDIUM, or HIGH.

    Boundary policy is explicit: health >= low threshold is LOW; health >= medium
    threshold is MEDIUM; lower health is HIGH. NaN maps to UNAVAILABLE.
    """
    config = validate_config(config)
    health = _scores(health_score, "health_score")
    finite = np.isfinite(health)
    if ((health[finite] < 0) | (health[finite] > 100)).any():
        raise ValueError("finite health scores must lie in [0, 100]")
    thresholds = config["risk"]
    risk = np.full(health.shape, UNAVAILABLE_RISK, dtype=f"<U{len(UNAVAILABLE_RISK)}")
    risk[finite & (health < thresholds["medium_health_min"])] = "HIGH"
    risk[finite & (health >= thresholds["medium_health_min"])
         & (health < thresholds["low_health_min"])] = "MEDIUM"
    risk[finite & (health >= thresholds["low_health_min"])] = "LOW"
    return risk


def assess_health(fusion_score, config):
    """Compute health and risk without using classifier labels or probabilities."""
    health = calculate_health_score(fusion_score)
    return HealthAssessment(health, classify_risk(health, config), np.isfinite(health))


def assess_feature_matrix(features, config):
    """Assess canonical model rows by reading only their final fusion-score column.

    Accepts one row or a batch. Missing values in individual sensor columns are
    allowed because a partial-sensor fusion score may still be available; the
    fusion value alone controls health availability.
    """
    values = np.asarray(features)
    if values.dtype.kind not in "iuf" or values.ndim not in (1, 2):
        raise ValueError("features must be one canonical numeric row or a row batch")
    values = np.atleast_2d(values)
    if not len(values) or values.shape[1] != len(FEATURE_COLUMNS):
        raise ValueError(f"features must contain {len(FEATURE_COLUMNS)} canonical columns")
    return assess_health(values[:, FEATURE_COLUMNS.index("fusion_score")], config)
