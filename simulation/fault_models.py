"""Simplified, uncalibrated actuator signals with independent run-level variation."""
from dataclasses import dataclass
import numpy as np
from config import validate_config
from schema import FAULT_LABELS


@dataclass
class SensorRun:
    run_id: str
    fault: str
    seed: int
    vibration: np.ndarray
    current: np.ndarray
    temperature: np.ndarray
    cycle: np.ndarray
    elapsed_seconds: np.ndarray
    severity: np.ndarray
    metadata: dict


def generate_run(config, fault, run_id, seed):
    """Generate arrays in memory. Dropouts are NaNs; metadata is never a feature.

    Vibration uses arbitrary amplitude units; current is A and temperature is °C.
    Temperature is sampled at each window start, after the preceding interval.
    """
    config = validate_config(config)
    if fault not in FAULT_LABELS:
        raise ValueError(f"unknown fault: {fault}")
    if not isinstance(run_id, str) or not run_id:
        raise ValueError("run_id must be a nonempty string")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    # Independent corruption stream preserves underlying signals when toggled.
    signal_seed, corruption_seed = np.random.SeedSequence(seed).spawn(2)
    rng, crng = np.random.default_rng(signal_seed), np.random.default_rng(corruption_seed)
    s, p, gains = config["simulation"], config["signals"], config["faults"][fault]
    n, fs = s["cycles_per_run"], s["sample_rate_hz"]
    samples = int(fs * s["window_seconds"])
    t = np.arange(samples) / fs
    severity = np.zeros(n) if fault == "healthy" else np.linspace(0, 1, n) ** s["severity_exponent"]
    load = rng.uniform(*p["load_range"])
    ambient = rng.uniform(*p["ambient_c_range"])
    scale = rng.uniform(*p["baseline_scale_range"])
    noise = rng.uniform(*p["noise_scale_range"])
    shaft = p["shaft_frequency_hz"] + rng.uniform(-p["shaft_variation_hz"], p["shaft_variation_hz"])
    vibration, current, temperature = np.empty((n, samples)), np.empty((n, samples)), np.empty(n)
    thermal = ambient + p["temperature_rise_c"] * load
    alpha = -np.expm1(-s["cycle_interval_seconds"] / p["thermal_time_constant_seconds"])
    frequencies = np.fft.rfftfreq(samples, 1 / fs)
    impulse_t = np.arange(max(1, int(8 * p["impact_decay_seconds"] * fs))) / fs
    kernel = np.exp(-impulse_t / p["impact_decay_seconds"]) * np.sin(2 * np.pi * p["bearing_resonance_hz"] * impulse_t)
    for i, severity_i in enumerate(severity):
        phase = rng.uniform(0, 2 * np.pi)
        angle = 2 * np.pi * shaft * t + phase
        white = rng.normal(size=samples)
        spectrum = np.fft.rfft(rng.normal(size=samples))
        spectrum[frequencies < p["bearing_highpass_hz"]] = 0
        broadband = np.fft.irfft(spectrum, n=samples)
        impulses = np.zeros(samples)
        count = rng.poisson(p["impact_rate_hz"] * s["window_seconds"])
        np.add.at(impulses, rng.integers(0, samples, size=count), rng.normal(size=count))
        impacts = np.convolve(impulses, kernel, mode="full")[:samples]
        vibration[i] = scale * load * (
            (p["vibration_fundamental"] + gains["fundamental_gain"] * severity_i) * np.sin(angle)
            + (p["vibration_second_harmonic"] + gains["harmonic_gain"] * severity_i) * np.sin(2 * angle)
            + severity_i * (gains["broadband_gain"] * broadband + gains["impact_gain"] * impacts)
        ) + p["vibration_noise_std"] * noise * white
        current[i] = (p["current_baseline_a"] * load
                      + gains["current_gain_a"] * severity_i * scale
                      + p["current_ripple_a"] * load * np.sin(angle)
                      + p["current_noise_std_a"] * noise * rng.normal(size=samples))
        if i:
            target = ambient + load * (p["temperature_rise_c"] + gains["temperature_gain_c"] * severity[i - 1])
            thermal += alpha * (target - thermal)
        temperature[i] = thermal + p["temperature_noise_std_c"] * noise * rng.normal()

    events = {}
    corruption = config["corruption"]
    for name, array, std in (
        ("vibration", vibration, p["vibration_noise_std"]),
        ("current", current, p["current_noise_std_a"]),
        ("temperature", temperature, p["temperature_noise_std_c"]),
    ):
        noisy = crng.random(n) < corruption["noise_probability"]
        dropout = crng.random(n) < corruption["dropout_probability"]
        # Additional independent noise makes the combined noise multiplier exact.
        array[noisy] += crng.normal(size=array[noisy].shape) * std * noise * np.sqrt(corruption["noise_multiplier"] ** 2 - 1)
        array[dropout] = np.nan
        events[name] = {"noisy_cycles": np.flatnonzero(noisy).tolist(), "dropout_cycles": np.flatnonzero(dropout).tolist()}
    return SensorRun(run_id, fault, seed, vibration, current, temperature,
                     np.arange(n), np.arange(n) * s["cycle_interval_seconds"], severity,
                     {"shaft_frequency_hz": shaft, "load": load, "ambient_c": ambient,
                      "baseline_scale": scale, "noise_scale": noise, "corruption": events})
