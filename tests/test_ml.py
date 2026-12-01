import json
from pathlib import Path

import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier

from config import load_config, validate_config
from ml.evaluate import evaluate_classifier, feature_importance
from ml.train import (grouped_split, load_model_bundle, partition_rows,
                      train_and_save, train_classifier)
from processing.build_dataset import build_feature_dataset, load_feature_dataset
from schema import FAULT_LABELS, FEATURE_COLUMNS
from simulation.generate_dataset import generate_dataset


@pytest.fixture
def training_dataset(tmp_path):
    config = load_config()
    config["simulation"].update(runs_per_condition=4, cycles_per_run=12)
    config["model"]["split"] = dict(train_runs_per_class=2,
                                      validation_runs_per_class=1,
                                      test_runs_per_class=1)
    raw, processed = tmp_path / "raw", tmp_path / "processed"
    generate_dataset(config, raw)
    build_feature_dataset(raw, processed)
    return processed, load_feature_dataset(processed), config


def test_grouped_split_is_stratified_disjoint_and_deterministic(training_dataset):
    _, dataset, config = training_dataset
    a = grouped_split(dataset, config)
    b = grouped_split(dataset, config)
    assert a == b
    assert set(a) == {"train", "validation", "test"}
    assert not (set(a["train"]) & set(a["validation"]))
    assert not (set(a["train"]) & set(a["test"]))
    assert not (set(a["validation"]) & set(a["test"]))
    assert set().union(*map(set, a.values())) == set(dataset.groups)
    run_fault = {run["run_id"]: run["fault"] for run in dataset.manifest["runs"]}
    for partition, expected in (("train", 2), ("validation", 1), ("test", 1)):
        for fault in FAULT_LABELS:
            assert sum(run_fault[run] == fault for run in a[partition]) == expected
        mask, coverage = partition_rows(dataset, a, partition)
        assert set(dataset.groups[mask]) == set(a[partition])
        assert coverage["excluded_rows"] == 0


def test_random_state_changes_assignment(training_dataset):
    _, dataset, config = training_dataset
    first = grouped_split(dataset, config)
    config["model"]["random_state"] = 99
    second = grouped_split(dataset, config)
    assert first != second


def test_training_and_metrics(training_dataset):
    _, dataset, config = training_dataset
    estimator, splits, coverage = train_classifier(dataset, config)
    assert isinstance(estimator, RandomForestClassifier)
    assert estimator.n_estimators == 30
    assert estimator.max_depth == 6
    assert estimator.min_samples_leaf == 2
    assert estimator.random_state == 42
    assert estimator.n_jobs == 1
    assert set(estimator.classes_) == set(FAULT_LABELS)
    assert estimator.n_features_in_ == len(FEATURE_COLUMNS)
    assert len(estimator.estimators_) == 30
    for partition in ("validation", "test"):
        mask, _ = partition_rows(dataset, splits, partition)
        result = evaluate_classifier(estimator, dataset.X[mask], dataset.y[mask])
        assert 0 <= result["accuracy"] <= 1
        assert sum(map(sum, result["confusion_matrix"])) == len(dataset.y[mask])
        assert result["confusion_matrix_labels"] == list(FAULT_LABELS)
        assert set(result["per_class"]) == set(FAULT_LABELS)
        assert sum(row["support"] for row in result["per_class"].values()) == len(dataset.y[mask])
    importance = feature_importance(estimator)
    assert [row["rank"] for row in importance] == list(range(1, 12))
    assert {row["feature"] for row in importance} == set(FEATURE_COLUMNS)
    assert sum(row["importance"] for row in importance) == pytest.approx(1)
    assert set(coverage) == set(splits)


def test_save_load_and_review_files(training_dataset, tmp_path):
    processed, dataset, config = training_dataset
    output = tmp_path / "artifacts"
    manifest, evaluations = train_and_save(processed, output)
    assert set(path.name for path in output.iterdir()) == {
        "model.joblib", "training_manifest.json", "metrics.json",
        "feature_importance.csv", "confusion_matrix_validation.csv",
        "confusion_matrix_test.csv",
    }
    bundle, loaded_manifest = load_model_bundle(output)
    assert loaded_manifest == manifest
    assert bundle["feature_columns"] == list(FEATURE_COLUMNS)
    assert bundle["splits"] == manifest["splits"]
    assert bundle["dataset_sha256"] == manifest["source"]["features_npz_sha256"]
    for partition in ("validation", "test"):
        mask, _ = partition_rows(dataset, bundle["splits"], partition)
        actual = evaluate_classifier(bundle["estimator"], dataset.X[mask], dataset.y[mask])
        assert actual == {k: v for k, v in evaluations[partition].items() if k != "coverage"}
    metrics = json.loads((output / "metrics.json").read_text())
    assert metrics["partitions"] == evaluations
    assert len((output / "feature_importance.csv").read_text().splitlines()) == 12
    for partition in ("validation", "test"):
        assert len((output / f"confusion_matrix_{partition}.csv").read_text().splitlines()) == 5
    with pytest.raises(FileExistsError):
        train_and_save(processed, output)
    new_manifest, _ = train_and_save(processed, output, overwrite=True)
    assert new_manifest["files"]["model.joblib"]["sha256"] == manifest["files"]["model.joblib"]["sha256"]
    (output / "notes.txt").write_text("keep")
    with pytest.raises(ValueError, match="unrelated"):
        train_and_save(processed, output, overwrite=True)


def test_loader_rejects_schema_and_checksum(training_dataset, tmp_path):
    processed, _, _ = training_dataset
    output = tmp_path / "artifacts"
    manifest, _ = train_and_save(processed, output)
    broken = json.loads(json.dumps(manifest))
    broken["feature_columns"].reverse()
    (output / "training_manifest.json").write_text(json.dumps(broken))
    with pytest.raises(ValueError, match="schema"):
        load_model_bundle(output)
    (output / "training_manifest.json").write_text(json.dumps(manifest))
    with (output / "model.joblib").open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        load_model_bundle(output)


def test_incomplete_rows_are_excluded_and_reported(training_dataset, tmp_path):
    processed, dataset, config = training_dataset
    # Modify an in-memory dataset: exclude one row from each partition without
    # altering any labels, groups, or feature values.
    splits = grouped_split(dataset, config)
    flags = dataset.arrays["classification_ready"].copy()
    for partition in splits:
        index = np.flatnonzero(np.isin(dataset.groups, splits[partition]))[0]
        flags[index] = False
    dataset.arrays["classification_ready"] = flags
    estimator, actual_splits, coverage = train_classifier(dataset, config)
    assert actual_splits == splits
    for partition in splits:
        assert coverage[partition]["excluded_rows"] == 1
        mask, reported = partition_rows(dataset, splits, partition)
        assert reported == coverage[partition]
        assert np.isfinite(dataset.X[mask]).all()
    assert estimator.n_features_in_ == 11


@pytest.mark.parametrize("bad_X,bad_y", [
    (np.zeros((0, 11)), np.array([], dtype=str)),
    (np.zeros((2, 10)), np.array(["healthy", "healthy"])),
    (np.full((2, 11), np.nan), np.array(["healthy", "healthy"])),
    (np.zeros((2, 11)), np.array(["healthy"])),
    (np.zeros((2, 11)), np.array(["healthy", "unknown"])),
])
def test_evaluation_rejects_invalid_inputs(bad_X, bad_y):
    estimator = RandomForestClassifier(n_estimators=1, random_state=1).fit(
        np.vstack([np.zeros((1, 11)), np.ones((1, 11))]),
        np.array(["healthy", "imbalance"]))
    with pytest.raises(ValueError):
        evaluate_classifier(estimator, bad_X, bad_y)


def test_split_requires_exact_run_counts(training_dataset):
    _, dataset, config = training_dataset
    config["model"]["split"]["train_runs_per_class"] += 1
    with pytest.raises(ValueError, match="configured split requires"):
        grouped_split(dataset, config)


@pytest.mark.parametrize("key,value", [
    ("train_runs_per_class", 0), ("validation_runs_per_class", 0),
    ("test_runs_per_class", 0), ("train_runs_per_class", 1.5),
])
def test_invalid_split_config(key, value):
    config = load_config()
    config["model"]["split"][key] = value
    with pytest.raises(ValueError):
        validate_config(config)


def test_previous_model_config_gets_split_defaults():
    config = load_config()
    expected = config["model"].pop("split")
    result = validate_config(config)
    assert result["model"]["split"] == expected
    assert "split" not in config["model"]
