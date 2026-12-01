"""Shared input contract for independent sensor windows."""
import numpy as np


def sensor_windows(samples):
    """Accept one real window or a nonempty batch; samples are on the last axis."""
    values = np.asarray(samples)
    if values.dtype.kind not in "iuf":
        raise ValueError("sensor samples must be real numeric values")
    values = values.astype(np.float64, copy=False)
    if values.ndim not in (1, 2) or values.size == 0 or values.shape[-1] < 4:
        raise ValueError("expected a window or batch with at least four samples per window")
    if not np.isfinite(values).all():
        raise ValueError("sensor samples contain NaN or infinity; handle sensor reliability before processing")
    return values
