"""Configuration loading with strict keys and numerical validation."""
from copy import deepcopy
from pathlib import Path
import math
import yaml

DEFAULT_PATH = Path(__file__).with_name("system.yaml")


def load_config(path=DEFAULT_PATH):
    with open(path, encoding="utf-8") as stream:
        return validate_config(yaml.safe_load(stream))


def validate_config(config):
    """Return a defensive copy; reject missing/unknown keys and invalid values."""
    with DEFAULT_PATH.open(encoding="utf-8") as stream:
        template = yaml.safe_load(stream)
    # Earlier manifests predate processing, features, or fusion. Supply only newly
    # introduced sections; missing keys within existing sections still fail.
    if isinstance(config, dict) and "processing" not in config:
        config = deepcopy(config)
        config["processing"] = deepcopy(template["processing"])
    elif isinstance(config, dict) and isinstance(config.get("processing"), dict):
        if "features" not in config["processing"]:
            config = deepcopy(config)
            config["processing"]["features"] = deepcopy(template["processing"]["features"])
    if isinstance(config, dict) and isinstance(config.get("fusion"), dict):
        config = deepcopy(config)
        for section in ("anomaly_ranges", "reliability"):
            if section not in config["fusion"]:
                config["fusion"][section] = deepcopy(template["fusion"][section])
    if isinstance(config, dict) and isinstance(config.get("model"), dict):
        if "split" not in config["model"]:
            config = deepcopy(config)
            config["model"]["split"] = deepcopy(template["model"]["split"])
    if isinstance(config, dict) and isinstance(config.get("rul"), dict):
        config = deepcopy(config)
        for name in ("minimum_samples", "minimum_degradation_per_cycle", "minimum_r_squared"):
            if name not in config["rul"]:
                config["rul"][name] = template["rul"][name]

    def check(value, expected, key):
        if isinstance(expected, dict):
            if not isinstance(value, dict) or value.keys() != expected.keys():
                raise ValueError(f"{key}: expected keys {list(expected)}")
            for name in expected:
                check(value[name], expected[name], f"{key}.{name}")
        elif isinstance(expected, list):
            if not isinstance(value, list) or len(value) != 2:
                raise ValueError(f"{key}: expected a two-value range")
            for item in value:
                check(item, 0.0, key)
            if value[0] > value[1]:
                raise ValueError(f"{key}: range must be ordered")
        elif isinstance(expected, bool):
            if not isinstance(value, bool):
                raise ValueError(f"{key}: expected a boolean")
        elif isinstance(expected, str):
            if not isinstance(value, str):
                raise ValueError(f"{key}: expected a string")
        elif (isinstance(value, bool) or not isinstance(value, (int, float))
              or not math.isfinite(value)):
            raise ValueError(f"{key}: expected a finite number")
        elif isinstance(expected, int) and not isinstance(value, int):
            raise ValueError(f"{key}: expected an integer")

    check(config, template, "config")
    s, p = config["simulation"], config["signals"]
    def require(condition, message):
        if not condition:
            raise ValueError(message)
    require(s["seed"] >= 0, "seed must be nonnegative")
    require(s["runs_per_condition"] >= 1 and s["cycles_per_run"] >= 2,
            "need at least one run and two cycles")
    require(s["sample_rate_hz"] > 0 and s["window_seconds"] > 0,
            "sampling parameters must be positive")
    samples = s["sample_rate_hz"] * s["window_seconds"]
    require(samples >= 2 and samples == int(samples), "window must contain an integer number of samples >= 2")
    require(s["cycle_interval_seconds"] >= s["window_seconds"], "cycle interval must cover the window")
    require(s["severity_exponent"] > 0, "severity exponent must be positive")
    for key, value in p.items():
        if isinstance(value, list):
            require(key == "ambient_c_range" or value[0] > 0, f"{key} must be positive")
        else:
            require(value >= 0, f"{key} must be nonnegative")
    require(p["thermal_time_constant_seconds"] > 0 and p["impact_decay_seconds"] > 0,
            "time constants must be positive")
    nyquist = s["sample_rate_hz"] / 2
    require(p["shaft_frequency_hz"] > p["shaft_variation_hz"], "shaft frequency must stay positive")
    require(2 * (p["shaft_frequency_hz"] + p["shaft_variation_hz"]) < nyquist,
            "shaft harmonics must be below Nyquist")
    require(0 < p["bearing_highpass_hz"] < p["bearing_resonance_hz"] < nyquist,
            "bearing frequencies must be ordered below Nyquist")
    filtering = config["processing"]["vibration_filter"]
    require(1 <= filtering["order"] <= 8, "filter prototype order must be in [1, 8]")
    require(0 < filtering["lowcut_hz"] < filtering["highcut_hz"] < nyquist,
            "filter cutoffs must be ordered strictly between zero and Nyquist")
    require(config["processing"]["fft"]["window"] in ("hann", "boxcar"),
            "FFT window must be hann or boxcar")
    features = config["processing"]["features"]
    require(filtering["lowcut_hz"] < features["band_split_hz"] < filtering["highcut_hz"],
            "feature band split must lie strictly inside the filter passband")
    require(features["vibration_rms_floor"] > 0, "vibration RMS floor must be positive")
    for fault, gains in config["faults"].items():
        require(all(v >= 0 for v in gains.values()), f"{fault} gains must be nonnegative")
        if fault == "healthy":
            require(all(v == 0 for v in gains.values()), "healthy gains must be zero")
    c = config["corruption"]
    require(all(0 <= c[k] <= 1 for k in ("noise_probability", "dropout_probability")), "corruption probabilities must be in [0, 1]")
    require(c["noise_multiplier"] >= 1, "noise multiplier must be >= 1")
    weights = config["fusion"]["base_weights"].values()
    require(all(w >= 0 for w in weights) and math.isclose(sum(weights), 1), "fusion weights must sum to one")
    for name, bounds in config["fusion"]["anomaly_ranges"].items():
        require(bounds[0] < bounds[1], f"{name} anomaly anchors must be strictly increasing")
    quality = config["fusion"]["reliability"]
    noise_low, noise_high = quality["vibration_noise_band_hz"]
    require(2 * (p["shaft_frequency_hz"] + p["shaft_variation_hz"]) < noise_low < noise_high < p["bearing_highpass_hz"],
            "vibration noise band must lie above shaft harmonics and below bearing broadband")
    for name in ("vibration_noise_limit", "current_noise_limit_a", "temperature_rate_limit_c_per_second"):
        require(quality[name] > 0, f"{name} must be positive")
    for name in ("vibration_valid_range", "current_valid_range_a", "temperature_valid_range_c"):
        require(quality[name][0] < quality[name][1], f"{name} must be strictly increasing")
    r, u = config["risk"], config["rul"]
    require(0 <= u["failure_health"] < r["medium_health_min"] < r["low_health_min"] <= 100, "health thresholds must be ordered in [0, 100]")
    require(2 <= u["minimum_samples"] <= u["history_samples"],
            "RUL sample limits must satisfy 2 <= minimum_samples <= history_samples")
    require(u["minimum_degradation_per_cycle"] > 0,
            "minimum RUL degradation rate must be positive")
    require(0 <= u["minimum_r_squared"] <= 1,
            "minimum RUL R-squared must lie in [0, 1]")
    m = config["model"]
    require(all(m[k] >= 1 for k in ("n_estimators", "max_depth", "min_samples_leaf")) and m["random_state"] >= 0, "invalid model parameters")
    split = m["split"]
    require(all(split[name] >= 1 for name in split), "each model split must contain at least one run per class")
    return deepcopy(config)
