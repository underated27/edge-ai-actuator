"""Create explicitly synthetic, 100 Hz three-sensor motor data and split arrays."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import platform
import shutil
import tempfile

import numpy as np
from scipy.signal import lfilter
import scipy

from motor5v.schema import CONDITIONS, FEATURES, ROW_COLUMNS

DEFAULT_CONFIG = Path(__file__).with_name("assumptions.json")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_settings(path=DEFAULT_CONFIG):
    settings = json.loads(Path(path).read_text())
    if settings["sample_rate_hz"] != 100 or settings["nominal_supply_v"] != 5.0:
        raise ValueError("this adapter is for the confirmed 5 V / 100 Hz rig")
    for key in ("seed", "virtual_motor_profiles", "repeats_per_condition", "seconds_per_run"):
        if type(settings[key]) is not int or settings[key] < 0:
            raise ValueError(f"{key} must be a nonnegative integer")
    if settings["virtual_motor_profiles"] < 4 or settings["repeats_per_condition"] < 1 or settings["seconds_per_run"] < 30:
        raise ValueError("need >=4 profiles, >=1 repeat and >=30 seconds")
    for key in ("normal_mean_current_a", "normal_vibration_amplitude_m_s2", "vibration_tone_hz",
                "ambient_temperature_c", "normal_temperature_rise_c", "current_adc_noise_v",
                "acceleration_noise_m_s2"):
        values = np.asarray(settings[key], dtype=float)
        if values.shape != (2,) or not np.isfinite(values).all() or not 0 < values[0] <= values[1]:
            raise ValueError(f"invalid assumed range: {key}")
    for key in ("current_zero_v", "adc_volts_per_amp", "temperature_noise_c",
                "acceleration_quantization_m_s2", "temperature_quantization_c"):
        if not np.isfinite(settings[key]) or settings[key] <= 0:
            raise ValueError(f"{key} must be finite and positive")
    if not 0 < settings["gravity_filter_alpha"] < 1:
        raise ValueError("gravity filter alpha must lie in (0,1)")
    if settings["vibration_tone_hz"][1] >= 50:
        raise ValueError("tone must be below the 100 Hz sampling Nyquist frequency")
    if not 0 < settings["normal_rpm_range"][0] <= settings["normal_rpm_range"][1] <= settings["maximum_rpm"]:
        raise ValueError("invalid user-specified RPM range")
    return settings


def dynamic_rms(acceleration, alpha=0.02):
    """Match live firmware: persistent g += alpha*(a-g); dynamic = a-g."""
    values = np.asarray(acceleration, dtype=float)
    if values.ndim != 3 or values.shape[2] != 3 or not np.isfinite(values).all():
        raise ValueError("expected finite [windows,samples,XYZ] acceleration")
    flat = values.reshape(-1, 3)
    gravity, _ = lfilter([alpha], [1., -(1. - alpha)], flat, axis=0,
                        zi=((1. - alpha) * flat[:1]))
    dynamic = (flat - gravity).reshape(values.shape)
    return np.sqrt(np.mean(np.sum(dynamic ** 2, axis=2), axis=1))


def make_run(settings, profile, condition, seed):
    rng = np.random.default_rng(seed)
    seconds, fs = settings["seconds_per_run"], settings["sample_rate_hz"]
    t = np.arange(seconds * fs) / fs
    times = np.arange(seconds)
    # Ten seconds of normal reference, followed by an explicitly excluded ramp.
    exposure = np.clip((t - 10.) / 10., 0., 1.)
    strength = np.clip((times - 10.) / 10., 0., 1.)
    running = condition != "stopped"
    current = profile["normal_current_a"] * rng.uniform(.85, 1.15)
    amplitude = profile["amplitude_m_s2"] * rng.uniform(.85, 1.15)
    frequency = np.clip(profile["tone_hz"] * rng.uniform(.95, 1.05), 5., 40.)
    phase = rng.uniform(0, 2*np.pi)
    rpm = profile["simulated_rpm"] if running else 0.
    load_extra = rng.uniform(.18, .55) if condition == "increased_load" else 0.
    vibration_extra = rng.uniform(.18, .7) if condition == "increased_vibration" else 0.
    if condition == "increased_load":
        vibration_extra = amplitude * rng.uniform(.1, .5)
    if condition == "increased_vibration":
        load_extra = rng.uniform(0., .07)
    mean_current = (current + load_extra * exposure) if running else np.zeros_like(t)
    ripple = (.015 * np.sin(2*np.pi*frequency*t + phase)) if running else np.zeros_like(t)
    polarity = profile["current_polarity"]
    adc_mv = np.round(1000 * (settings["current_zero_v"] + polarity *
                      (mean_current + ripple) * settings["adc_volts_per_amp"] +
                      rng.normal(0, profile["adc_noise_v"], len(t)))).astype(np.uint16)
    measured_current = (adc_mv.astype(float)/1000 - settings["current_zero_v"]) / settings["adc_volts_per_amp"]
    vibration = np.zeros((len(t), 3))
    if running:
        scale = amplitude + vibration_extra * exposure
        for axis, gain in enumerate((1., .7, .45)):
            vibration[:, axis] = gain*scale*np.sin(2*np.pi*frequency*t + phase + axis*.8)
            vibration[:, axis] += .4*gain*scale*np.sin(2*np.pi*(rpm/60.)*t + phase + axis*.8)
        # Generic additional in-band excitation; no bearing-fault claim.
        if condition == "increased_vibration":
            vibration += rng.normal(0, .12, vibration.shape) * exposure[:, None]
    acceleration = vibration + profile["gravity_m_s2"] + rng.normal(
        0, profile["accel_noise_m_s2"], vibration.shape)
    step = settings["acceleration_quantization_m_s2"]
    acceleration = (np.round(acceleration/step)*step).reshape(seconds, fs, 3).astype(np.float32)
    base_temperature = profile["ambient_c"] + (profile["normal_rise_c"] if running else 0.)
    temperature = np.full(seconds, base_temperature)
    if condition == "warmer_operation":
        target = rng.uniform(48., 60.)
        temperature += (target-base_temperature)*(1-np.exp(-np.maximum(times-10, 0)/rng.uniform(25., 55.)))
    elif condition == "increased_load":
        temperature += rng.uniform(2., 7.)*(1-np.exp(-np.maximum(times-10, 0)/60.))
    temperature += rng.normal(0, settings["temperature_noise_c"], seconds)
    temp_step = settings["temperature_quantization_c"]
    temperature = np.round(temperature/temp_step)*temp_step
    current_windows = measured_current.reshape(seconds, fs)
    rms = dynamic_rms(acceleration, settings["gravity_filter_alpha"])
    labels, eligible = [], []
    for second in range(seconds):
        label = condition
        if running and condition != "normal_running":
            if second < 10: label = "normal_running"
            elif strength[second] < 1 or (condition == "warmer_operation" and temperature[second] < 42.):
                label = "transition"
        labels.append(label)
        eligible.append(second >= 3 and label != "transition")
    return {
        "acceleration_m_s2": acceleration,
        "current_a": current_windows.astype(np.float32),
        "adc_mv": adc_mv.reshape(seconds, fs),
        "temperature_c": temperature.astype(np.float32),
        "elapsed_seconds": times.astype(np.float64),
        "vibration_rms_m_s2": rms,
        "current_mean_a": current_windows.mean(axis=1),
        "condition_label": np.asarray(labels),
        "training_eligible": np.asarray(eligible, dtype=bool),
        "simulated_rpm": np.full(seconds, rpm, dtype=np.float32),
    }


def generate(output, settings):
    output = Path(output).absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"refusing to overwrite {output}; select a new output")
    output.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(settings["seed"])
    profile_count = settings["virtual_motor_profiles"]
    assignment = rng.permutation(profile_count).tolist()
    splits = {"train": assignment[:-3], "validation": assignment[-3:-2], "test": assignment[-2:]}
    manifest = {
        "format_version": 1, "kind": "motor5v_three_sensor_windows",
        "data_origin": "synthetic", "settings": settings, "conditions": CONDITIONS,
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
        "model_feature_columns": FEATURES,
        "split_policy": "Disjoint virtual motor profiles; no profile or run crosses partitions. All repetitions and conditions from a profile share its partition.",
        "label_policy": "Assumed operating conditions, not diagnosed mechanical fault causes. Transitions and startup are retained but excluded from training arrays.",
        "rul_policy": "No physical failure events or RUL targets exist; blanks are intentional.",
        "sensor_units": {"acceleration": "m/s2", "vibration_rms": "m/s2", "current": "A", "temperature": "degC"},
        "profiles": [], "runs": [], "files": {},
    }
    records, arrays = [], {name: [] for name in splits}
    with tempfile.TemporaryDirectory(prefix=".motor5v-", dir=output.parent) as temp:
        stage = Path(temp)/"dataset"; (stage/"raw").mkdir(parents=True)
        for number in range(profile_count):
            profile_id = f"virtual_motor_{number:02d}"
            partition = next(name for name, ids in splits.items() if number in ids)
            profile = {"motor_id": profile_id, "partition": partition,
                       "current_polarity": int(rng.choice([-1, 1]))}
            for key, source in (("normal_current_a", "normal_mean_current_a"),
                ("amplitude_m_s2", "normal_vibration_amplitude_m_s2"), ("tone_hz", "vibration_tone_hz"),
                ("ambient_c", "ambient_temperature_c"), ("normal_rise_c", "normal_temperature_rise_c"),
                ("adc_noise_v", "current_adc_noise_v"), ("accel_noise_m_s2", "acceleration_noise_m_s2")):
                profile[key] = float(rng.uniform(*settings[source]))
            direction = rng.normal(size=3); direction /= np.linalg.norm(direction)
            profile["gravity_m_s2"] = (direction*9.80665).tolist()
            manifest["profiles"].append(profile)
            for condition in CONDITIONS:
                for repeat in range(settings["repeats_per_condition"]):
                    run_id = f"{profile_id}_{condition}_{repeat:02d}"
                    seed = int(rng.integers(0, 2**63))
                    # Each profile has normal-range repetitions and a maximum-speed
                    # repetition. This is not a measured-speed evaluation protocol.
                    rpm = float(settings["maximum_rpm"] if repeat == 2 else
                                rng.uniform(*settings["normal_rpm_range"]))
                    run_profile = dict(profile, simulated_rpm=rpm)
                    data = make_run(settings, run_profile, condition, seed)
                    filename = f"raw/{run_id}.npz"
                    np.savez_compressed(stage/filename, **data)
                    manifest["runs"].append({"run_id": run_id, "motor_id": profile_id,
                        "partition": partition, "scenario": condition, "seed": seed,
                        "simulated_rpm": rpm if condition != "stopped" else 0.,
                        "archive": filename, "sha256": sha256(stage/filename)})
                    for second in range(settings["seconds_per_run"]):
                        mean = float(data["current_mean_a"][second])
                        row = dict(zip(ROW_COLUMNS, [
                            "synthetic", run_id, profile_id, partition, condition,
                            str(data["condition_label"][second]), "generator_assumption", second, 5.0,
                            float(data["simulated_rpm"][second]),
                            float(data["vibration_rms_m_s2"][second]), mean, abs(mean),
                            float(data["temperature_c"][second]),
                            float(data["adc_mv"][second].mean()/1000), settings["current_zero_v"],
                            100, 100, 1000, True, True, bool(data["training_eligible"][second]), "", False]))
                        records.append(row)
                        if row["training_eligible"]: arrays[partition].append(row)
        with (stage/"windows.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=ROW_COLUMNS); writer.writeheader(); writer.writerows(records)
        for partition, rows in arrays.items():
            np.savez_compressed(stage/f"{partition}.npz",
                X=np.asarray([[row[key] for key in FEATURES] for row in rows], dtype=np.float32),
                y=np.asarray([row["condition_label"] for row in rows]),
                run_id=np.asarray([row["run_id"] for row in rows]),
                motor_id=np.asarray([row["motor_id"] for row in rows]),
                elapsed_seconds=np.asarray([row["elapsed_seconds"] for row in rows]),
                feature_columns=np.asarray(FEATURES))
        manifest["summary"] = {"run_count": len(manifest["runs"]), "window_count": len(records),
            "raw_sample_instants": len(records)*100,
            "training_eligible_windows": sum(len(rows) for rows in arrays.values()),
            "labels_all_windows": dict(Counter(row["condition_label"] for row in records)),
            "partitions": {key: {"eligible_windows": len(rows),
                "run_count": len({row["run_id"] for row in rows}),
                "profiles": sorted({row["motor_id"] for row in rows}),
                "labels": dict(Counter(row["condition_label"] for row in rows))} for key, rows in arrays.items()}}
        shutil.copyfile(Path(__file__).with_name("README.md"), stage/"README.md")
        for name in ("windows.csv", "train.npz", "validation.npz", "test.npz", "README.md"):
            manifest["files"][name] = {"sha256": sha256(stage/name)}
        (stage/"manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False)+"\n")
        # Publish a completed directory without replacing any existing output.
        if output.exists(): raise FileExistsError(output)
        shutil.move(str(stage), str(output))
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=Path("data/motor5v/synthetic_v1"))
    args = parser.parse_args()
    try: manifest = generate(args.output, load_settings(args.config))
    except (ValueError, OSError) as error: parser.error(str(error))
    print(json.dumps(manifest["summary"], indent=2))


if __name__ == "__main__":
    main()
