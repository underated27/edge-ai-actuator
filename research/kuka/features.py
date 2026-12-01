"""Separate MAT adapter with anti-aliased bandwidth experiments and named inputs."""
import argparse
from datetime import datetime
from fractions import Fraction
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.signal import resample_poly, welch

RATES = (10240, 3200, 100)
SPEEDS = (10, 50, 100)
VIB_NAMES = ("rms", "crest", "kurtosis", "power_5_40", "power_40_180", "power_180_1500", "power_1500_4000")
CUR_NAMES = ("mean", "rms", "std", "crest", "kurtosis")
COLUMNS = tuple(f"acc_{axis}_{name}" for axis in range(6) for name in VIB_NAMES) + tuple(
    f"current_j{joint}_{name}" for joint in (2, 3) for name in CUR_NAMES) + (
    "temperature_j2", "temperature_j3", "temperature_j2_above_ambient", "temperature_j3_above_ambient", "temperature_ambient")
GROUPS = (np.arange(42), np.arange(42, 52), np.arange(52, 57))
ROOT = Path(__file__).resolve().parents[2]
EVENTS = [("2023-01-19T19:13:00", 0), ("2023-04-20T16:32:00", 1),
          ("2023-04-24T13:00:00", 2), ("2023-04-26T13:15:00", 3)]


def phase(timestamp):
    for boundary, label in EVENTS:
        if timestamp <= boundary:
            return label
    return 4


def resample(values, source_rate, target_rate):
    if target_rate >= source_rate - 1e-6:
        return np.asarray(values, dtype=float)
    ratio = Fraction(target_rate / source_rate).limit_denominator(10000)
    return resample_poly(values, ratio.numerator, ratio.denominator, axis=0, padtype="line")


def moments(values, center=False):
    values = np.asarray(values, dtype=float)
    mean = values.mean(axis=0)
    centered = values - mean
    std = np.sqrt(np.mean(centered ** 2, axis=0))
    base = centered if center else values
    rms = np.sqrt(np.mean(base ** 2, axis=0))
    crest = np.max(abs(base), axis=0) / np.maximum(rms, 1e-12)
    kurtosis = np.mean(centered ** 4, axis=0) / np.maximum(std ** 4, 1e-24) - 3
    return mean, rms, std, crest, kurtosis


def acceleration_features(values, source_rate, target_rate):
    if len(values) < 4 or not np.isfinite(values).all():
        return np.full(42, np.nan), 0.
    a = resample(values, source_rate, target_rate)
    rate = min(source_rate, target_rate)
    _, rms, std, crest, kurtosis = moments(a, center=True)
    frequencies, density = welch(a, fs=rate, nperseg=min(len(a), round(rate)),
                                 noverlap=0, axis=0, detrend="constant", scaling="density")
    total = density[(frequencies >= 5) & (frequencies <= 4000)].sum(axis=0)
    bands = []
    for low, high in ((5, 40), (40, 180), (180, 1500), (1500, 4000.0001)):
        bands.append(density[(frequencies >= low) & (frequencies < high)].sum(axis=0) / np.maximum(total, 1e-20))
    # Flatline validation is an availability test, not a high-vibration rejection.
    quality = float((std > 1e-10).all() and (np.std(values,axis=0)>1e-10).all())
    return np.column_stack([rms, crest, kurtosis, *bands]).ravel(), quality


def current_features(values, source_rate, target_rate):
    # Joint 6 is an acquisition trigger, never an input.
    values = values[:, :2]
    if len(values) < 4 or not np.isfinite(values).all():
        return np.full(10, np.nan), 0.
    a = resample(values, source_rate, min(source_rate, target_rate))
    mean, rms, std, crest, kurtosis = moments(a)
    return np.column_stack([mean, rms, std, crest, kurtosis]).ravel(), float((std > 1e-10).all() and (np.std(values,axis=0)>1e-10).all())


def motion_features(frame, sample_rates, target_rate):
    vibration, vq = acceleration_features(frame["Acc"], sample_rates[0], target_rate)
    current, iq = current_features(frame["Curr"], sample_rates[1], 100 if target_rate == 100 else sample_rates[1])
    t = np.asarray(frame["RTD"], dtype=float)
    if t.ndim != 2 or t.shape[1] != 3 or not len(t) or not np.isfinite(t).all():
        temperature, tq, context = np.full(5, np.nan), 0., np.full(2, np.nan)
    else:
        j2, j3, ambient = t.mean(axis=0)
        temperature, tq, context = np.array([j2, j3, j2 - ambient, j3 - ambient, ambient]), 1., np.array([j3, ambient])
    return np.r_[vibration, current, temperature], np.array([vq, iq, tq]), context


def extract_record(path):
    data = loadmat(path, simplify_cells=True)
    obj = data[path.stem]
    rates = np.asarray(obj["Props"], dtype=float)
    if rates.shape != (3,) or not np.isfinite(rates).all() or (rates <= 0).any():
        raise ValueError("invalid sample rates")
    values, quality, contexts = [], [], []
    for target in RATES:
        rows, qs, cs = [], [], []
        for joint in (2, 3):
            for speed in SPEEDS:
                frame = obj[f"Joint_{joint}"][f"Speed_{speed}"]
                for key, width in (("Acc", 6), ("Curr", 3), ("RTD", 3)):
                    if np.asarray(frame[key]).ndim != 2 or np.asarray(frame[key]).shape[1] != width:
                        raise ValueError(f"invalid {key} shape")
                row, q, c = motion_features(frame, rates, target)
                rows.append(row); qs.append(q); cs.append(c)
        values.append(rows); quality.append(qs); contexts.append(cs)
    return np.array(values), np.array(quality), np.array(contexts), rates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT.parent / "Datasets")
    parser.add_argument("--output", type=Path, default=ROOT / "research/kuka/artifacts")
    args = parser.parse_args()
    if args.output.is_symlink() or args.dataset.resolve() in args.output.resolve().parents:
        parser.error("output must be separate from the source datasets")
    cache = args.output / "feature_cache"
    cache.mkdir(parents=True, exist_ok=True)
    schema_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    paths = sorted(args.dataset.rglob("*.mat"), key=lambda p: datetime.strptime(p.stem, "F_%d_%b_%Y_%H_%M_%S"))
    if len({p.name for p in paths}) != len(paths):
        raise ValueError("duplicate recording identifiers")
    values, quality, contexts, metadata = [], [], [], []
    for index, path in enumerate(paths):
        source_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        saved = cache / f"{path.stem}.npz"
        reuse = False
        if saved.exists():
            with np.load(saved, allow_pickle=False) as prior:
                reuse = str(prior["source_hash"]) == source_hash and str(prior["schema_hash"]) == schema_hash
        if not reuse:
            x, q, c, rates = extract_record(path)
            np.savez_compressed(saved, values=x, quality=q, contexts=c, rates=rates, source_hash=source_hash, schema_hash=schema_hash)
        with np.load(saved, allow_pickle=False) as result:
            values.append(result["values"]); quality.append(result["quality"]); contexts.append(result["contexts"])
            rates = result["rates"].tolist()
        timestamp = datetime.strptime(path.stem, "F_%d_%b_%Y_%H_%M_%S").isoformat()
        metadata.append({"record_id": path.stem, "file": str(path.relative_to(args.dataset)), "timestamp": timestamp,
                         "day": timestamp[:10], "month": timestamp[:7], "phase": phase(timestamp),
                         "source_sha256": source_hash, "sample_rates_hz": rates})
        if (index + 1) % 20 == 0 or index == len(paths) - 1:
            print(f"Features: {index + 1}/{len(paths)} complete", flush=True)
    np.savez_compressed(args.output / "features.npz", values=np.array(values), quality=np.array(quality), contexts=np.array(contexts))
    manifest = {"columns": COLUMNS, "rates": RATES, "groups": [g.tolist() for g in GROUPS], "records": metadata,
                "schema_sha256": schema_hash, "dataset_sha256": hashlib.sha256((args.output / "features.npz").read_bytes()).hexdigest(),
                "context_order": [f"joint_{j}_speed_{s}" for j in (2, 3) for s in SPEEDS],
                "label_provenance": "Publisher README suggested event phases applied to filename timestamps; no direct physical failure-time labels.",
                "scope": "Whole completed motion segments. Bandwidth variants simulate filtering/resampling, not a different sensor's transfer function."}
    (args.output / "feature_manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
