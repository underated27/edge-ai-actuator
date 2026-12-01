"""One-sided real FFT with explicit amplitude and mean-square normalization."""
from dataclasses import dataclass
import numpy as np
from processing._validation import sensor_windows


@dataclass(frozen=True)
class Spectrum:
    frequency_hz: np.ndarray
    amplitude: np.ndarray
    power: np.ndarray
    sample_rate_hz: float
    sample_count: int
    window: str
    remove_mean: bool

    @property
    def bin_width_hz(self):
        return self.sample_rate_hz / self.sample_count


def compute_spectrum(samples, sample_rate_hz, *, window, remove_mean):
    """Return spectra on the last axis for a real window or batch.

    Amplitude corrects for window coherent gain (same units as input); power is
    mean-square contribution per bin (input units squared), NOT amplitude squared
    or a density per Hz. Summing power gives sum((x*w)**2)/sum(w**2), where x is
    optionally demeaned. With boxcar this is exactly the input mean square.
    Hann uses the periodic definition 0.5 - 0.5*cos(2*pi*n/N).
    """
    values = sensor_windows(samples)
    if (isinstance(sample_rate_hz, (bool, np.bool_))
            or not isinstance(sample_rate_hz, (int, float, np.integer, np.floating))
            or not np.isfinite(sample_rate_hz) or sample_rate_hz <= 0):
        raise ValueError("sample_rate_hz must be a positive finite number")
    if not isinstance(window, str) or window not in ("hann", "boxcar"):
        raise ValueError("window must be hann or boxcar")
    if not isinstance(remove_mean, bool):
        raise ValueError("remove_mean must be a boolean")
    n = values.shape[-1]
    weights = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)
               if window == "hann" else np.ones(n))
    centered = values - values.mean(axis=-1, keepdims=True) if remove_mean else values
    transform = np.fft.rfft(centered * weights, axis=-1)
    factor = np.full(n // 2 + 1, 2.0)
    factor[0] = 1.0
    if n % 2 == 0:
        factor[-1] = 1.0  # Only even-length windows contain a Nyquist bin.
    return Spectrum(
        frequency_hz=np.fft.rfftfreq(n, d=1 / sample_rate_hz),
        amplitude=np.abs(transform) * factor / weights.sum(),
        power=np.abs(transform) ** 2 * factor / (n * np.sum(weights ** 2)),
        sample_rate_hz=float(sample_rate_hz), sample_count=n,
        window=window, remove_mean=remove_mean,
    )
