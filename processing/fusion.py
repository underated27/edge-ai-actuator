"""Fixed anomaly anchors, adaptive weights, and sensor-preserving model rows."""
from dataclasses import dataclass
import numpy as np
from config import validate_config
from processing.features import FeatureBatch, extract_features
from processing.reliability import assess_reliability
from schema import FEATURE_COLUMNS, SENSOR_FEATURE_COLUMNS, SENSOR_FEATURE_GROUPS, SENSOR_NAMES


@dataclass(frozen=True)
class FusionBatch:
    sensor_features: FeatureBatch
    values: np.ndarray
    anomaly_scores: dict
    reliability: dict
    weights: dict
    fusion_score: np.ndarray
    fusion_available: np.ndarray
    classification_ready: np.ndarray

    @property
    def columns(self):
        return FEATURE_COLUMNS


def fuse_features(features, reliability, config):
    """Fuse FeatureBatch with explicit per-sensor reliability arrays in [0, 1].

    Missing/nonfinite sensor features force that sensor's effective reliability to
    zero. No usable positive base weight => NaN score and all-zero weights.
    Classifier readiness requires all sensor groups plus fusion to be available;
    readiness does not guarantee diagnostic accuracy or model confidence.
    """
    config = validate_config(config)
    if not isinstance(features, FeatureBatch):
        raise ValueError("features must be a FeatureBatch in canonical sensor order")
    values = np.asarray(features.values)
    if values.dtype.kind not in "iuf" or values.ndim != 2 or values.shape[1] != len(SENSOR_FEATURE_COLUMNS) or not len(values):
        raise ValueError("expected a nonempty canonical sensor feature matrix")
    count = len(values)
    available_slope = np.asarray(features.temperature_slope_available)
    if available_slope.dtype.kind != "b" or available_slope.shape != (count,):
        raise ValueError("temperature slope availability must be a boolean per row")
    if not isinstance(reliability, dict) or set(reliability) != set(SENSOR_NAMES):
        raise ValueError("reliability must contain vibration, current, and temperature")
    supplied = {}
    for name in SENSOR_NAMES:
        r = np.asarray(reliability[name])
        if r.dtype.kind not in "iuf" or r.shape != (count,) or not np.isfinite(r).all() or ((r < 0) | (r > 1)).any():
            raise ValueError(f"{name} reliability must have one finite [0, 1] value per row")
        supplied[name] = r.astype(float, copy=True)
    columns = {name: values[:, index] for index, name in enumerate(SENSOR_FEATURE_COLUMNS)}
    ranges = config["fusion"]["anomaly_ranges"]
    def normalize(name):
        low, high = ranges[name]
        # Clipping before subtracting also bounds extreme finite feature inputs.
        return (np.clip(columns[name], low, high) - low) / (high - low)
    anomalies = {
        "vibration": np.maximum(normalize("vib_rms"), normalize("high_band_energy")),
        "current": normalize("current_rms"),
        "temperature": np.maximum(normalize("temperature"), np.where(available_slope, normalize("temperature_slope"), 0.0)),
    }
    for name in SENSOR_NAMES:
        group_valid = np.column_stack([np.isfinite(columns[column]) for column in SENSOR_FEATURE_GROUPS[name]]).all(axis=-1)
        supplied[name] = np.where(group_valid, supplied[name], 0.0)
        anomalies[name] = np.where(group_valid, anomalies[name], np.nan)
    raw = {name: config["fusion"]["base_weights"][name] * supplied[name] for name in SENSOR_NAMES}
    total = sum(raw.values())
    available = total > 0
    weights = {name: np.divide(raw[name], total, out=np.zeros(count), where=available) for name in SENSOR_NAMES}
    score = sum(weights[name] * np.nan_to_num(anomalies[name], nan=0.0) for name in SENSOR_NAMES)
    score = np.where(available, np.clip(score, 0.0, 1.0), np.nan)
    ready = available & np.isfinite(values).all(axis=-1) & np.column_stack([supplied[name] > 0 for name in SENSOR_NAMES]).all(axis=-1)
    model_features = {**columns, "fusion_score": score}
    model_values = np.column_stack([model_features[name] for name in FEATURE_COLUMNS])
    return FusionBatch(features, model_values, anomalies, supplied, weights, score, available, ready)


def extract_and_fuse(vibration, current, temperature, elapsed_seconds, config, *,
                     previous_temperature=None, previous_elapsed_seconds=None):
    """Observation-only raw pipeline, tolerating sensor dropouts without imputation.

    Returns (FusionBatch, SensorQuality). Temporary zero placeholders permit the
    strict extractor to evaluate surviving sensors; every unusable sensor feature
    is restored to NaN before it is returned. No substitute measurements become
    classifier inputs. A missing temperature breaks slope history for one step.
    """
    config = validate_config(config)
    quality = assess_reliability(vibration, current, temperature, elapsed_seconds, config,
                                previous_temperature=previous_temperature,
                                previous_elapsed_seconds=previous_elapsed_seconds)
    v, i = (np.asarray(x, dtype=float) for x in (vibration, current))
    v, i = (x.reshape(-1, x.shape[-1]) for x in (v, i))
    temp = np.atleast_1d(np.asarray(temperature, dtype=float))
    # Only finite/in-range values are passed to the strict numerical extractor.
    safe = {
        "vibration": np.where(quality.usable["vibration"][:, None], v, 0.0),
        "current": np.where(quality.usable["current"][:, None], i, 0.0),
        "temperature": np.where(quality.usable["temperature"], temp, 0.0),
    }
    history = {}
    if previous_temperature is not None and quality.diagnostics["temperature_rate_available"][0]:
        history = {"previous_temperature": previous_temperature, "previous_elapsed_seconds": previous_elapsed_seconds}
    features = extract_features(safe["vibration"], safe["current"], safe["temperature"], elapsed_seconds, config, **history)
    values = features.values.copy()
    slope_available = quality.diagnostics["temperature_rate_available"].copy()
    values[~slope_available, SENSOR_FEATURE_COLUMNS.index("temperature_slope")] = 0.0
    for name in SENSOR_NAMES:
        for column in SENSOR_FEATURE_GROUPS[name]:
            values[~quality.usable[name], SENSOR_FEATURE_COLUMNS.index(column)] = np.nan
    features = FeatureBatch(values, features.elapsed_seconds, slope_available)
    return fuse_features(features, quality.reliability, config), quality
