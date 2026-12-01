"""Measured classifier features relative to an explicitly verified healthy reference.

References are per actuator, never fitted from future observations or fault labels.
Raw signal processing, fusion and health retain their independent 11-field schema.
"""
import numpy as np
from schema import FEATURE_COLUMNS

RELATIVE_COLUMNS = ("vib_rms", "vib_peak", "low_band_energy", "high_band_energy",
                    "current_rms", "current_mean")
CLASSIFIER_FEATURE_COLUMNS = (*FEATURE_COLUMNS,
    *(f"{name}_relative_to_baseline" for name in RELATIVE_COLUMNS),
    "temperature_change", "high_band_fraction")
DENOMINATOR_FLOOR = 1e-9
PREPROCESSING = {"kind": "healthy_baseline_v1", "denominator_floor": DENOMINATOR_FLOOR,
                 "raw_feature_columns": list(FEATURE_COLUMNS),
                 "reference_policy": "Explicit known-healthy reference per actuator; never infer health from the first arbitrary observation."}


def healthy_reference(rows):
    """Average one or more verified healthy, complete raw-feature windows."""
    rows = np.asarray(rows)
    if (rows.dtype.kind not in "iuf" or rows.ndim not in (1, 2)
            or rows.shape[-1] != len(FEATURE_COLUMNS) or rows.size == 0
            or not np.isfinite(rows).all()):
        raise ValueError("healthy baseline must contain finite canonical raw features")
    with np.errstate(over="ignore", invalid="ignore"):
        reference = np.atleast_2d(rows).astype(float).mean(axis=0)
    if not np.isfinite(reference).all():
        raise ValueError("healthy baseline means must remain finite")
    for name in RELATIVE_COLUMNS:
        if reference[FEATURE_COLUMNS.index(name)] <= DENOMINATOR_FLOOR:
            raise ValueError(f"healthy baseline {name} must exceed the denominator floor")
    return reference


def classifier_features(rows, reference):
    """Return 19 columns in shared training/export order; never mutate inputs."""
    reference = healthy_reference(reference)
    rows = np.asarray(rows)
    if (rows.dtype.kind not in "iuf" or rows.ndim not in (1, 2)
            or rows.shape[-1] != len(FEATURE_COLUMNS) or rows.size == 0):
        raise ValueError("expected canonical raw feature rows")
    raw = np.atleast_2d(rows).astype(float)
    index = [FEATURE_COLUMNS.index(name) for name in RELATIVE_COLUMNS]
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        relative = raw[:, index] / np.maximum(abs(reference[index]), DENOMINATOR_FLOOR) - 1.
        temperature = raw[:, FEATURE_COLUMNS.index("temperature")] - reference[FEATURE_COLUMNS.index("temperature")]
        low, high = (raw[:, FEATURE_COLUMNS.index(name)] for name in ("low_band_energy", "high_band_energy"))
        fraction = high / np.maximum(low + high, DENOMINATOR_FLOOR)
    return np.column_stack([raw, relative, temperature, fraction])


def dataset_classifier_features(dataset, feature_columns):
    """Replay the simulator's explicitly annotated zero-severity starting reference.

    Failure to supply a complete healthy start rejects commissioning, rather than
    selecting a later observation or a healthy row from another run/partition.
    """
    if list(feature_columns) == list(FEATURE_COLUMNS):
        return dataset.X.copy()
    if list(feature_columns) != list(CLASSIFIER_FEATURE_COLUMNS):
        raise ValueError("unknown classifier feature schema")
    out = np.empty((len(dataset.X), len(CLASSIFIER_FEATURE_COLUMNS)))
    for group in np.unique(dataset.groups):
        indices = np.flatnonzero(dataset.groups == group)
        first = indices[np.argmin(dataset.arrays["cycle"][indices])]
        if dataset.arrays["severity"][first] != 0 or not dataset.arrays["classification_ready"][first]:
            raise ValueError(f"{group}: commissioning requires a complete zero-severity healthy start")
        out[indices] = classifier_features(dataset.X[indices], dataset.X[first])
    return out


def model_feature_columns(estimator):
    count = getattr(estimator, "n_features_in_", None)
    if count == len(FEATURE_COLUMNS):
        return FEATURE_COLUMNS
    if count == len(CLASSIFIER_FEATURE_COLUMNS):
        return CLASSIFIER_FEATURE_COLUMNS
    raise ValueError("classifier feature schema is incompatible")
