"""Train and evaluate a compact Random Forest using fault-stratified run groups."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import tempfile

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier

from config import validate_config
from ml.evaluate import evaluate_classifier, feature_importance, write_evaluation
from processing.build_dataset import load_feature_dataset
from schema import FAULT_LABELS, FEATURE_COLUMNS
from ml.commissioning import (CLASSIFIER_FEATURE_COLUMNS, PREPROCESSING,
                              dataset_classifier_features)

ARTIFACT_FILES = {"model.joblib", "training_manifest.json", "metrics.json",
                  "feature_importance.csv", "confusion_matrix_validation.csv",
                  "confusion_matrix_test.csv"}


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def grouped_split(dataset, config):
    """Assign complete run IDs within each fault; return stable lists per partition."""
    config = validate_config(config)
    counts = config["model"]["split"]
    rng = np.random.default_rng(config["model"]["random_state"])
    partitions = {"train": [], "validation": [], "test": []}
    fault_by_run = {run["run_id"]: run["fault"] for run in dataset.manifest["runs"]}
    if set(fault_by_run) != set(np.unique(dataset.groups)):
        raise ValueError("dataset run groups disagree with its manifest")
    for fault in FAULT_LABELS:
        run_ids = sorted(run_id for run_id, label in fault_by_run.items() if label == fault)
        expected = sum(counts.values())
        if len(run_ids) != expected:
            raise ValueError(f"{fault} has {len(run_ids)} runs; configured split requires {expected}")
        shuffled = np.asarray(run_ids)[rng.permutation(len(run_ids))].tolist()
        train_stop = counts["train_runs_per_class"]
        validation_stop = train_stop + counts["validation_runs_per_class"]
        partitions["train"].extend(shuffled[:train_stop])
        partitions["validation"].extend(shuffled[train_stop:validation_stop])
        partitions["test"].extend(shuffled[validation_stop:])
    return {name: sorted(ids) for name, ids in partitions.items()}


def partition_rows(dataset, splits, partition, *, ready_only=True):
    if partition not in splits:
        raise ValueError(f"unknown partition: {partition}")
    mask = np.isin(dataset.groups, splits[partition])
    total = int(mask.sum())
    ready = mask & dataset.arrays["classification_ready"]
    selected = ready if ready_only else mask
    return selected, {"total_rows": total, "classifier_ready_rows": int(ready.sum()),
                      "excluded_rows": total - int(ready.sum()),
                      "run_count": len(splits[partition])}


def train_classifier(dataset, config, *, commissioned=False):
    """Fit on training runs only and return estimator, split, and coverage metadata."""
    config = validate_config(config)
    splits = grouped_split(dataset, config)
    coverage = {}
    for partition in splits:
        mask, coverage[partition] = partition_rows(dataset, splits, partition)
        labels = dataset.y[mask]
        if len(labels) == 0 or set(labels) != set(FAULT_LABELS):
            raise ValueError(f"{partition} must have classifier-ready rows from every fault")
    train_mask, _ = partition_rows(dataset, splits, "train")
    settings = config["model"]
    estimator = RandomForestClassifier(
        n_estimators=settings["n_estimators"], max_depth=settings["max_depth"],
        min_samples_leaf=settings["min_samples_leaf"],
        random_state=settings["random_state"], n_jobs=1,
    )
    columns = CLASSIFIER_FEATURE_COLUMNS if commissioned else FEATURE_COLUMNS
    X = dataset_classifier_features(dataset, columns)
    estimator.fit(X[train_mask], dataset.y[train_mask])
    if set(estimator.classes_) != set(FAULT_LABELS):
        raise ValueError("trained classifier does not contain every fault class")
    return estimator, splits, coverage


def train_and_save(dataset_directory, output, *, overwrite=False, commissioned=False):
    """Train once, evaluate fixed validation/test groups, and stage artifact outputs."""
    dataset_directory, output = Path(dataset_directory).absolute(), Path(output).absolute()
    if output.is_symlink():
        raise ValueError("model output must not be a symlink")
    if output.exists():
        if not overwrite:
            raise FileExistsError(f"{output} exists; pass --overwrite explicitly")
        if not output.is_dir() or any(p.name not in ARTIFACT_FILES | {".gitkeep"}
                                      or not p.is_file() or p.is_symlink() for p in output.iterdir()):
            raise ValueError("model output contains unrelated files or is not a regular directory")
    dataset = load_feature_dataset(dataset_directory)
    config = validate_config(dataset.manifest["config"])
    estimator, splits, coverage = train_classifier(dataset, config, commissioned=commissioned)
    columns = CLASSIFIER_FEATURE_COLUMNS if commissioned else FEATURE_COLUMNS
    X = dataset_classifier_features(dataset, columns)
    evaluations = {}
    for partition in ("validation", "test"):
        mask, _ = partition_rows(dataset, splits, partition)
        metrics = evaluate_classifier(estimator, X[mask], dataset.y[mask])
        metrics["coverage"] = coverage[partition]
        evaluations[partition] = metrics
    importance = feature_importance(estimator)
    dataset_hash = _sha256(dataset_directory / "features.npz")
    bundle = {"format_version": 1, "kind": "actuator_random_forest",
              "estimator": estimator, "feature_columns": list(columns),
              "fault_labels": list(FAULT_LABELS), "config": config, "splits": splits,
              "dataset_sha256": dataset_hash}
    manifest = {
        "format_version": 1, "kind": "actuator_random_forest",
        "feature_columns": list(columns), "fault_labels": list(FAULT_LABELS),
        "config": config, "splits": splits, "coverage": coverage,
        "source": {"directory": str(dataset_directory), "features_npz_sha256": dataset_hash,
                   "processed_manifest": dataset.manifest},
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "scikit_learn": sklearn.__version__, "joblib": joblib.__version__},
        "evaluation_policy": "Window-level validation and test metrics on classifier_ready rows only; complete runs are disjoint across partitions.",
    }
    if commissioned:
        bundle["preprocessing"] = dict(PREPROCESSING)
        manifest["preprocessing"] = dict(PREPROCESSING)
        manifest["evaluation_policy"] += " Baseline is each simulator run's complete zero-severity first window; later rows never define it."
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".model-", dir=output.parent) as staging:
        staging = Path(staging)
        joblib.dump(bundle, staging / "model.joblib", compress=3)
        manifest["files"] = {"model.joblib": {"sha256": _sha256(staging / "model.joblib")}}
        (staging / "training_manifest.json").write_text(
            json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        write_evaluation(staging, evaluations, importance)
        output.mkdir(exist_ok=True)
        for name in ("model.joblib", "metrics.json", "feature_importance.csv",
                     "confusion_matrix_validation.csv", "confusion_matrix_test.csv",
                     "training_manifest.json"):
            os.replace(staging / name, output / name)
    return manifest, evaluations


def load_model_bundle(directory):
    """Load a trusted local joblib artifact after manifest checksum/schema checks.

    Joblib uses pickle semantics. Never call this on an untrusted model directory.
    """
    directory = Path(directory)
    try:
        manifest = json.loads((directory / "training_manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(f"cannot read training manifest: {error}") from error
    if (manifest.get("kind") != "actuator_random_forest" or manifest.get("format_version") != 1
            or manifest.get("feature_columns") not in (list(FEATURE_COLUMNS), list(CLASSIFIER_FEATURE_COLUMNS))
            or manifest.get("fault_labels") != list(FAULT_LABELS)):
        raise ValueError("model manifest schema does not match canonical ordering")
    expected = manifest.get("files", {}).get("model.joblib", {}).get("sha256")
    if _sha256(directory / "model.joblib") != expected:
        raise ValueError("model checksum mismatch")
    bundle = joblib.load(directory / "model.joblib")
    if (not isinstance(bundle, dict) or bundle.get("kind") != "actuator_random_forest"
            or bundle.get("feature_columns") != manifest.get("feature_columns")
            or bundle.get("fault_labels") != list(FAULT_LABELS)
            or bundle.get("splits") != manifest.get("splits")):
        raise ValueError("model bundle metadata disagrees with its manifest")
    estimator = bundle.get("estimator")
    if (not isinstance(estimator, RandomForestClassifier) or set(estimator.classes_) != set(FAULT_LABELS)
            or estimator.n_features_in_ != len(bundle["feature_columns"])):
        raise ValueError("model bundle does not contain the expected classifier")
    expected = PREPROCESSING if bundle["feature_columns"] == list(CLASSIFIER_FEATURE_COLUMNS) else None
    if bundle.get("preprocessing") != expected or manifest.get("preprocessing") != expected:
        raise ValueError("model preprocessing metadata disagrees with its schema")
    return bundle, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/processed/default"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--feature-mode", choices=("commissioned", "raw"), default="commissioned")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    args.output = args.output or Path("ml/artifacts/commissioned" if args.feature_mode == "commissioned" else "ml/artifacts/default")
    try:
        manifest, evaluations = train_and_save(args.dataset, args.output, overwrite=args.overwrite,
                                               commissioned=args.feature_mode == "commissioned")
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Trained {manifest['config']['model']['n_estimators']}-tree Random Forest; "
          f"validation accuracy={evaluations['validation']['accuracy']:.4f}, "
          f"test accuracy={evaluations['test']['accuracy']:.4f}; wrote {args.output.resolve()}")


if __name__ == "__main__":
    main()
