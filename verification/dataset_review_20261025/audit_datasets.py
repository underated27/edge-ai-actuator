"""Read-only audit of the supplied KUKA recordings; never assign health labels.

Run with the project's environment from any working directory. Output is isolated
from training artifacts. Each source MAT file is loaded once, then released.
"""
import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.io import loadmat

JOINTS = ("Joint_2", "Joint_3")
SPEEDS = ("Speed_10", "Speed_50", "Speed_100")
CHANNELS = {"Acc": 6, "Curr": 3, "RTD": 3}


def recording_time(path):
    return datetime.strptime(path.stem, "F_%d_%b_%Y_%H_%M_%S")


def inspect(path, root):
    raw = path.read_bytes()
    row = {"file": str(path.relative_to(root)), "bytes": len(raw),
           "sha256": hashlib.sha256(raw).hexdigest(),
           "timestamp_from_filename": recording_time(path).isoformat(),
           "label": None, "issues": [], "conditions": []}
    del raw
    data = loadmat(path, simplify_cells=True)
    names = [name for name in data if not name.startswith("__")]
    if names != [path.stem]:
        row["issues"].append(f"Unexpected top-level variables: {names}")
    obj = data[path.stem]
    row["fields"] = list(obj)
    props = np.asarray(obj["Props"], dtype=float)
    if props.shape != (3,) or not np.isfinite(props).all() or (props <= 0).any():
        raise ValueError("Props must contain three finite positive sample rates")
    row["sample_rates_hz"] = dict(zip(CHANNELS, props.tolist()))
    if any("fault" in key.lower() or "label" in key.lower() for key in obj):
        row["issues"].append("Potential label field requires manual review")
    for joint in JOINTS:
        for speed in SPEEDS:
            frame = obj[joint][speed]
            condition = {"joint": joint, "speed_setting_percent": int(speed.split("_")[1]), "channels": {}}
            for channel, width in CHANNELS.items():
                values = np.asarray(frame[channel])
                if values.ndim != 2 or values.shape[1] != width or values.dtype.kind not in "fiu":
                    raise ValueError(f"Unexpected {joint}/{speed}/{channel} shape or dtype")
                finite = np.isfinite(values)
                bad = int(values.size - finite.sum())
                stats = {"shape": list(values.shape), "nonfinite_values": bad,
                         "duration_n_over_fs_seconds": len(values) / row["sample_rates_hz"][channel]}
                if bad:
                    row["issues"].append(f"{joint}/{speed}/{channel}: {bad} nonfinite values")
                else:
                    stats.update({"mean_by_column": values.mean(axis=0).tolist(),
                                  "std_by_column": values.std(axis=0).tolist(),
                                  "minimum_by_column": values.min(axis=0).tolist(),
                                  "maximum_by_column": values.max(axis=0).tolist()})
                    constant = np.flatnonzero(values.ptp(axis=0) == 0) if hasattr(values, "ptp") else np.flatnonzero(np.ptp(values, axis=0) == 0)
                    if len(constant):
                        row["issues"].append(f"{joint}/{speed}/{channel}: constant columns {constant.tolist()}")
                condition["channels"][channel] = stats
            row["conditions"].append(condition)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path(__file__).resolve().parents[3] / "Datasets")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    root = args.dataset.resolve()
    paths = sorted(root.rglob("*.mat"), key=recording_time)
    if not paths:
        parser.error("no MAT files found")
    if args.output.resolve() == root or root in args.output.resolve().parents:
        parser.error("audit outputs must be outside the source dataset")
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    rows, failed = [], []
    for index, path in enumerate(paths):
        try:
            rows.append(inspect(path, root))
        except Exception as error:
            failed.append({"file": str(path.relative_to(root)), "error": repr(error)})
        if (index + 1) % 25 == 0 or index == len(paths) - 1:
            print(f"Inspected {index + 1}/{len(paths)} recordings; failed={len(failed)}", flush=True)
    hashes = Counter(row["sha256"] for row in rows)
    folders = {}
    for folder in sorted({Path(row["file"]).parts[0] for row in rows}):
        selected = [row for row in rows if Path(row["file"]).parts[0] == folder]
        folders[folder] = {"files": len(selected), "bytes": sum(row["bytes"] for row in selected),
                           "first_timestamp": min(row["timestamp_from_filename"] for row in selected),
                           "last_timestamp": max(row["timestamp_from_filename"] for row in selected),
                           "rates": [dict(zip(CHANNELS, rates)) for rates in
                                     sorted({tuple(row["sample_rates_hz"].values()) for row in selected})]}
    summary = {"files_found": len(paths), "files_loaded": len(rows), "failed": failed,
               "total_bytes": sum(path.stat().st_size for path in paths), "folders": folders,
               "non_mat_files": [str(p.relative_to(root)) for p in root.rglob("*") if p.is_file() and p.suffix != ".mat"],
               "duplicate_sha256_groups": [[row["file"] for row in rows if row["sha256"] == key]
                                            for key, count in hashes.items() if count > 1],
               "records_with_issues": [{"file": row["file"], "issues": row["issues"]} for row in rows if row["issues"]],
               "conditions_checked": sum(len(row["conditions"]) for row in rows),
               "label_policy": "No labels inferred from date, month, joint number, temperature or filenames.",
               "seconds": time.monotonic() - started}
    (args.output / "audit_records.json").write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
    (args.output / "audit_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
