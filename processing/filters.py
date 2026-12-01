"""Causal SOS vibration filtering, independently initialized for each snapshot."""
import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi
from config import validate_config
from processing._validation import sensor_windows


def design_vibration_filter(config):
    """Return SOS rows [b0, b1, b2, a0, a1, a2] for later C export.

    The configured order is the Butterworth prototype order; a band-pass filter
    has twice that total order. Coefficients use float64 in Python.
    """
    config = validate_config(config)
    settings = config["processing"]["vibration_filter"]
    return butter(settings["order"], [settings["lowcut_hz"], settings["highcut_hz"]],
                  btype="bandpass", fs=config["simulation"]["sample_rate_hz"], output="sos")


def filter_vibration(samples, config):
    """Return filtered samples of the same shape without modifying the input.

    No filter state crosses windows: these are separated snapshots. Each window
    starts from steady-state delays for its first value. This suppresses a startup
    transient from a DC offset; signal-dependent transients still exist. No samples
    are trimmed, so the sample grid and one-second duration remain unchanged.
    """
    values = sensor_windows(samples)
    sos = design_vibration_filter(config)
    initial = sosfilt_zi(sos)
    rows = values.reshape(-1, values.shape[-1])
    result = np.empty_like(rows)
    for index, row in enumerate(rows):
        result[index], _ = sosfilt(sos, row, zi=initial * row[0])
    return result.reshape(values.shape)
