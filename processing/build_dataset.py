"""Build provenance-preserving feature datasets; no fitting or splitting occurs."""
import argparse
import csv
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import platform
import tempfile

import numpy as np
import scipy
import yaml

from config import validate_config
from processing.fusion import extract_and_fuse
from schema import FAULT_LABELS, FEATURE_COLUMNS, SENSOR_NAMES

RAW_ARRAYS = {"vibration", "current", "temperature", "cycle", "elapsed_seconds", "severity"}
OUTPUT_FILES = {"features.npz", "features.csv", "manifest.json"}
VECTOR_ARRAYS = ("y", "run_id", "cycle", "elapsed_seconds", "severity",
                 "classification_ready", "fusion_available", "temperature_slope_available")
SENSOR_ARRAYS = ("anomaly_scores", "reliability", "weights", "sensor_usable")
DIAGNOSTIC_ARRAYS = ("vibration_noise_estimate", "current_noise_estimate_a",
                     "temperature_abs_rate_c_per_second")


@dataclass(frozen=True)
class ProcessedDataset:
    arrays: dict
    manifest: dict

    @property
    def X(self):
        return self.arrays["X"]

    @property
    def y(self):
        return self.arrays["y"]

    @property
    def groups(self):
        return self.arrays["run_id"]


def _hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(f"cannot read JSON manifest {path}: {error}") from error


def _validate_run(entry, arrays, config):
    """Validate annotations and shape, allowing missing/nonfinite sensor readings."""
    if set(arrays) != RAW_ARRAYS:
        raise ValueError(f"{entry['run_id']}: unexpected raw archive schema")
    for name, value in arrays.items():
        if value.dtype.kind not in "iuf":
            raise ValueError(f"{entry['run_id']}: {name} must be a real numeric array")
    s = config["simulation"]
    n, samples = s["cycles_per_run"], int(s["sample_rate_hz"] * s["window_seconds"])
    for name in ("vibration", "current"):
        if arrays[name].shape != (n, samples):
            raise ValueError(f"{entry['run_id']}: {name} shape must be {(n, samples)}")
    for name in ("temperature", "cycle", "elapsed_seconds", "severity"):
        if arrays[name].shape != (n,):
            raise ValueError(f"{entry['run_id']}: {name} must have one value per cycle")
    cycle, times, severity = (arrays[k] for k in ("cycle", "elapsed_seconds", "severity"))
    if cycle.dtype.kind not in "iu" or (cycle < 0).any() or (cycle[1:] <= cycle[:-1]).any():
        raise ValueError(f"{entry['run_id']}: cycle indices must be nonnegative increasing integers")
    if not np.isfinite(times).all() or (times < 0).any() or (times[1:] <= times[:-1]).any():
        raise ValueError(f"{entry['run_id']}: elapsed times must be finite, nonnegative, and increasing")
    if not np.isfinite(severity).all() or ((severity < 0) | (severity > 1)).any() or (severity[1:] < severity[:-1]).any():
        raise ValueError(f"{entry['run_id']}: severity must increase within [0, 1]")
    if entry["fault"] == "healthy" and severity.any():
        raise ValueError(f"{entry['run_id']}: healthy severity must be zero")


def _read_source(source):
    manifest = _json(source / "manifest.json")
    if not isinstance(manifest, dict) or manifest.get("format_version") != 1:
        raise ValueError("unsupported raw manifest version")
    config = validate_config(manifest.get("config"))
    runs = manifest.get("runs")
    if not isinstance(runs, list) or not runs:
        raise ValueError("raw manifest must contain a nonempty run list")
    ids, paths = set(), set()
    for entry in runs:
        if not isinstance(entry, dict):
            raise ValueError("each run entry must be a mapping")
        run_id, fault, name, seed = (entry.get(k) for k in ("run_id", "fault", "archive", "seed"))
        if not isinstance(run_id, str) or not run_id or run_id in ids:
            raise ValueError("run IDs must be nonempty and unique")
        if fault not in FAULT_LABELS:
            raise ValueError(f"{run_id}: unknown fault label")
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError(f"{run_id}: seed must be a nonnegative integer")
        if (not isinstance(name, str) or not name or Path(name).name != name
                or not name.endswith(".npz") or name in paths):
            raise ValueError(f"{run_id}: archive must be a unique local .npz filename")
        path = source / name
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"{run_id}: archive must be an existing regular file")
        ids.add(run_id)
        paths.add(name)
    return manifest, config


def _write_csv(path, data):
    columns = {"run_id": data["run_id"], "fault": data["y"], "cycle": data["cycle"],
               "elapsed_seconds": data["elapsed_seconds"], "severity": data["severity"]}
    columns.update({name: data["X"][:, i] for i, name in enumerate(FEATURE_COLUMNS)})
    for name in ("classification_ready", "fusion_available", "temperature_slope_available"):
        columns[name] = data[name]
    for name in SENSOR_ARRAYS:
        for i, sensor in enumerate(SENSOR_NAMES):
            columns[f"{name}_{sensor}"] = data[name][:, i]
    columns.update({name: data[name] for name in DIAGNOSTIC_ARRAYS})
    def cell(value):
        if isinstance(value, (float, np.floating)) and not np.isfinite(value):
            return ""  # Missing values are blank in the inspection CSV.
        return value.item() if isinstance(value, np.generic) else value
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows([cell(value) for value in row] for row in zip(*columns.values()))


def build_feature_dataset(source, output, *, overwrite=False):
    """Process every source run independently, preserving all rows and annotations.

    Source manifest order defines row order. Source configuration is upgraded using
    the existing default migration rules, then frozen in the output manifest. No
    evaluation data is used to fit anomaly anchors or any other transformation.
    """
    source, output = Path(source).absolute(), Path(output).absolute()
    src_resolved, out_resolved = source.resolve(), output.resolve()
    if src_resolved == out_resolved or src_resolved in out_resolved.parents or out_resolved in src_resolved.parents:
        raise ValueError("raw source and processed output directories must not overlap")
    if output.is_symlink():
        raise ValueError("processed output must not be a symlink")
    if output.exists():
        if not overwrite:
            raise FileExistsError(f"{output} exists; pass --overwrite explicitly")
        if not output.is_dir() or any(p.name not in OUTPUT_FILES | {".gitkeep"}
                                      or not p.is_file() or p.is_symlink() for p in output.iterdir()):
            raise ValueError("output contains unrelated files or is not a regular directory")
    raw_manifest_hash = _hash(source / "manifest.json")
    raw_manifest, config = _read_source(source)
    blocks, runs = [], []
    row_start = 0
    for entry in raw_manifest["runs"]:
        path = source / entry["archive"]
        source_hash = _hash(path)
        try:
            with np.load(path, allow_pickle=False) as archive:
                raw = {name: archive[name] for name in archive.files}
        except (OSError, ValueError, EOFError) as error:
            raise ValueError(f"{entry['run_id']}: cannot read sensor archive: {error}") from error
        _validate_run(entry, raw, config)
        # A separate call per run explicitly resets temperature history.
        fused, quality = extract_and_fuse(raw["vibration"], raw["current"], raw["temperature"], raw["elapsed_seconds"], config)
        n = len(fused.values)
        block = {
            "X": fused.values, "y": np.full(n, entry["fault"]), "run_id": np.full(n, entry["run_id"]),
            "cycle": raw["cycle"], "elapsed_seconds": raw["elapsed_seconds"], "severity": raw["severity"],
            "classification_ready": fused.classification_ready, "fusion_available": fused.fusion_available,
            "temperature_slope_available": fused.sensor_features.temperature_slope_available,
            "anomaly_scores": np.column_stack([fused.anomaly_scores[s] for s in SENSOR_NAMES]),
            "reliability": np.column_stack([fused.reliability[s] for s in SENSOR_NAMES]),
            "weights": np.column_stack([fused.weights[s] for s in SENSOR_NAMES]),
            "sensor_usable": np.column_stack([quality.usable[s] for s in SENSOR_NAMES]),
            **{name: quality.diagnostics[name] for name in DIAGNOSTIC_ARRAYS},
        }
        if source_hash != _hash(path):
            raise ValueError(f"{entry['run_id']}: source archive changed during processing")
        blocks.append(block)
        runs.append({"run_id": entry["run_id"], "fault": entry["fault"], "seed": entry["seed"],
                     "archive": entry["archive"], "sha256": source_hash,
                     "row_start": row_start, "row_stop": row_start + n,
                     "classification_ready_rows": int(fused.classification_ready.sum())})
        row_start += n
    if raw_manifest_hash != _hash(source / "manifest.json"):
        raise ValueError("source manifest changed during processing")
    data = {name: np.concatenate([block[name] for block in blocks], axis=0) for name in blocks[0]}
    manifest = {
        "format_version": 1, "kind": "actuator_feature_dataset",
        "feature_columns": list(FEATURE_COLUMNS), "sensor_columns": list(SENSOR_NAMES),
        "fault_labels": list(FAULT_LABELS), "config": config,
        "source": {"directory": str(source), "manifest_sha256": raw_manifest_hash, "manifest": raw_manifest},
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__, "PyYAML": yaml.__version__},
        "runs": runs, "row_count": row_start,
        "classification_ready_rows": int(data["classification_ready"].sum()),
        "fusion_available_rows": int(data["fusion_available"].sum()),
        "class_counts": {fault: {"rows": int((data["y"] == fault).sum()),
                                 "classification_ready_rows": int(((data["y"] == fault) & data["classification_ready"]).sum()),
                                 "runs": sum(run["fault"] == fault for run in runs)} for fault in FAULT_LABELS},
        "row_policy": "All source cycles retained, including incomplete and zero-severity rows; filter classification_ready explicitly for classifier use.",
        "split_policy": "No split assigned. Group by run_id before fitting or evaluating any learned transform or model.",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".features-", dir=output.parent) as staging:
        staging = Path(staging)
        np.savez_compressed(staging / "features.npz", **data)
        _write_csv(staging / "features.csv", data)
        manifest["files"] = {name: {"sha256": _hash(staging / name)} for name in ("features.npz", "features.csv")}
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        # Generation failure cannot modify existing outputs. Publication is per-file;
        # no concurrent writers are supported. The manifest is replaced last.
        output.mkdir(exist_ok=True)
        for name in ("features.npz", "features.csv", "manifest.json"):
            os.replace(staging / name, output / name)
    return manifest


def load_feature_dataset(directory):
    """Load numeric/Unicode arrays with no pickle; verify schema and content hash.

    Returns all rows, not an implicitly filtered or split training matrix.
    """
    directory = Path(directory)
    manifest = _json(directory / "manifest.json")
    if not isinstance(manifest, dict) or manifest.get("kind") != "actuator_feature_dataset" or manifest.get("format_version") != 1:
        raise ValueError("unsupported processed dataset format")
    if (manifest.get("feature_columns") != list(FEATURE_COLUMNS)
            or manifest.get("sensor_columns") != list(SENSOR_NAMES)
            or manifest.get("fault_labels") != list(FAULT_LABELS)):
        raise ValueError("processed dataset schema does not match canonical ordering")
    expected_hash = manifest.get("files", {}).get("features.npz", {}).get("sha256")
    if _hash(directory / "features.npz") != expected_hash:
        raise ValueError("processed archive checksum mismatch")
    with np.load(directory / "features.npz", allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    n = manifest.get("row_count")
    if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
        raise ValueError("invalid processed row count")
    shapes = {"X": (n, len(FEATURE_COLUMNS)), **{name: (n,) for name in VECTOR_ARRAYS + DIAGNOSTIC_ARRAYS},
              **{name: (n, len(SENSOR_NAMES)) for name in SENSOR_ARRAYS}}
    if set(arrays) != set(shapes) or any(arrays[k].shape != shape for k, shape in shapes.items()):
        raise ValueError("processed archive has invalid array shapes or names")
    bool_names = {"classification_ready", "fusion_available", "temperature_slope_available", "sensor_usable"}
    for name, values in arrays.items():
        allowed = "U" if name in ("y", "run_id") else "b" if name in bool_names else "iu" if name == "cycle" else "iuf"
        if values.dtype.kind not in allowed:
            raise ValueError(f"processed {name} has an invalid dtype")
    if not np.isin(arrays["y"], FAULT_LABELS).all() or not np.isfinite(arrays["X"][arrays["classification_ready"]]).all():
        raise ValueError("invalid labels or nonfinite classifier-ready features")
    offset = 0
    runs = manifest.get("runs")
    if not isinstance(runs, list) or not runs:
        raise ValueError("missing processed run boundaries")
    seen = set()
    for run in runs:
        if not isinstance(run, dict):
            raise ValueError("invalid run boundary")
        start, stop, group = run.get("row_start"), run.get("row_stop"), run.get("run_id")
        if (not isinstance(start, int) or not isinstance(stop, int) or start != offset
                or not start < stop <= n or not isinstance(group, str) or not group or group in seen):
            raise ValueError("invalid processed run boundaries or duplicate groups")
        if not (arrays["run_id"][start:stop] == group).all() or not (arrays["y"][start:stop] == run.get("fault")).all():
            raise ValueError("processed row annotations disagree with run manifest")
        seen.add(group)
        offset = stop
    if offset != n:
        raise ValueError("run boundaries do not cover all rows")
    return ProcessedDataset(arrays, manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data/raw/default"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/default"))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    try:
        result = build_feature_dataset(args.source, args.output, overwrite=args.overwrite)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Wrote {result['row_count']} rows from {len(result['runs'])} runs to {args.output.resolve()}; "
          f"{result['classification_ready_rows']} classifier-ready rows")


if __name__ == "__main__":
    main()
