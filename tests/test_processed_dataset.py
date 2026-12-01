import csv
import json
import subprocess
import sys

import numpy as np
import pytest

from config import load_config
from processing.build_dataset import build_feature_dataset, load_feature_dataset
from processing.fusion import extract_and_fuse
from schema import FAULT_LABELS, FEATURE_COLUMNS, SENSOR_NAMES
from simulation.generate_dataset import generate_dataset


@pytest.fixture
def raw_dataset(tmp_path):
    config = load_config()
    config["simulation"].update(runs_per_condition=2, cycles_per_run=3)
    source = tmp_path / "raw"
    manifest = generate_dataset(config, source)
    return source, manifest


def rewrite_manifest(path, manifest):
    path.write_text(json.dumps(manifest), encoding="utf-8")


def rewrite_archive(path, mutate):
    with np.load(path, allow_pickle=False) as archive:
        data = {name: archive[name] for name in archive.files}
    mutate(data)
    np.savez_compressed(path, **data)


def test_roundtrip_matches_pipeline_and_preserves_groups(raw_dataset, tmp_path):
    source, raw_manifest = raw_dataset
    output = tmp_path / "processed"
    manifest = build_feature_dataset(source, output)
    dataset = load_feature_dataset(output)
    assert dataset.X.shape == (24, 11)
    assert manifest["feature_columns"] == list(FEATURE_COLUMNS)
    assert manifest["sensor_columns"] == list(SENSOR_NAMES)
    assert dataset.manifest == manifest
    assert manifest["source"]["manifest"] == raw_manifest
    assert manifest["classification_ready_rows"] == 24
    assert set(manifest["class_counts"]) == set(FAULT_LABELS)
    for fault in FAULT_LABELS:
        assert manifest["class_counts"][fault] == dict(rows=6, classification_ready_rows=6, runs=2)
    for entry, run in zip(raw_manifest["runs"], manifest["runs"]):
        rows = slice(run["row_start"], run["row_stop"])
        with np.load(source / entry["archive"], allow_pickle=False) as raw:
            expected, quality = extract_and_fuse(raw["vibration"], raw["current"], raw["temperature"], raw["elapsed_seconds"], manifest["config"])
            np.testing.assert_array_equal(dataset.X[rows], expected.values)
            for name in ("cycle", "elapsed_seconds", "severity"):
                np.testing.assert_array_equal(dataset.arrays[name][rows], raw[name])
        assert (dataset.groups[rows] == entry["run_id"]).all()
        assert (dataset.y[rows] == entry["fault"]).all()
        assert not dataset.arrays["temperature_slope_available"][run["row_start"]]
        assert dataset.X[run["row_start"], FEATURE_COLUMNS.index("temperature_slope")] == 0
    # Label/severity annotations never replace actual model features at severity 0.
    assert (dataset.arrays["severity"] == 0).sum() >= 8
    assert all(name not in FEATURE_COLUMNS for name in ("fault", "run_id", "severity"))
    with (output / "features.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 24
    assert float(rows[0]["vib_rms"]) == dataset.X[0, 0]
    assert rows[0]["run_id"] == dataset.groups[0]


def test_corruption_keeps_all_rows_and_blank_csv(tmp_path):
    config = load_config()
    config["simulation"].update(runs_per_condition=1, cycles_per_run=3)
    config["corruption"]["dropout_probability"] = 1.
    source, output = tmp_path / "raw", tmp_path / "processed"
    generate_dataset(config, source)
    manifest = build_feature_dataset(source, output)
    dataset = load_feature_dataset(output)
    assert dataset.X.shape == (12, 11)
    assert np.isnan(dataset.X).all()
    assert manifest["classification_ready_rows"] == manifest["fusion_available_rows"] == 0
    assert not dataset.arrays["classification_ready"].any()
    assert not dataset.arrays["sensor_usable"].any()
    assert not dataset.arrays["weights"].any()
    with (output / "features.csv").open(newline="") as stream:
        row = next(csv.DictReader(stream))
    assert row["fusion_score"] == row["vib_rms"] == ""
    assert row["fault"] == "healthy"


def test_overwrite_and_failure_leave_previous_dataset_intact(raw_dataset, tmp_path):
    source, raw_manifest = raw_dataset
    output = tmp_path / "processed"
    manifest = build_feature_dataset(source, output)
    with pytest.raises(FileExistsError):
        build_feature_dataset(source, output)
    assert build_feature_dataset(source, output, overwrite=True) == manifest
    old_bytes = {p.name: p.read_bytes() for p in output.iterdir()}
    # Fail on the last run, after earlier runs have already been processed.
    path = source / raw_manifest["runs"][-1]["archive"]
    rewrite_archive(path, lambda data: data.update(temperature=np.zeros(2)))
    with pytest.raises(ValueError, match="one value per cycle"):
        build_feature_dataset(source, output, overwrite=True)
    assert {p.name: p.read_bytes() for p in output.iterdir()} == old_bytes
    (output / "notes.txt").write_text("preserve")
    with pytest.raises(ValueError, match="unrelated"):
        build_feature_dataset(source, output, overwrite=True)


@pytest.mark.parametrize("mutation", ["duplicate_id", "duplicate_archive", "traversal", "unknown_label", "missing_file"])
def test_rejects_bad_source_manifest(raw_dataset, tmp_path, mutation):
    source, manifest = raw_dataset
    if mutation == "duplicate_id":
        manifest["runs"][1]["run_id"] = manifest["runs"][0]["run_id"]
    elif mutation == "duplicate_archive":
        manifest["runs"][1]["archive"] = manifest["runs"][0]["archive"]
    elif mutation == "traversal":
        manifest["runs"][0]["archive"] = "../outside.npz"
    elif mutation == "unknown_label":
        manifest["runs"][0]["fault"] = "unknown"
    else:
        manifest["runs"][0]["archive"] = "missing.npz"
    rewrite_manifest(source / "manifest.json", manifest)
    with pytest.raises(ValueError):
        build_feature_dataset(source, tmp_path / "processed")


@pytest.mark.parametrize("name,value", [("cycle", np.array([0, 0, 2])),
                                       ("elapsed_seconds", np.array([0, np.nan, 120])),
                                       ("severity", np.array([0, 0, 1.1]))])
def test_rejects_invalid_annotations(raw_dataset, tmp_path, name, value):
    source, manifest = raw_dataset
    rewrite_archive(source / manifest["runs"][0]["archive"], lambda data: data.update({name: value}))
    with pytest.raises(ValueError):
        build_feature_dataset(source, tmp_path / "processed")


def test_no_source_output_overlap(raw_dataset):
    source, _ = raw_dataset
    for output in (source, source / "processed", source.parent):
        with pytest.raises(ValueError, match="overlap"):
            build_feature_dataset(source, output, overwrite=True)


def test_loader_checks_order_checksum_and_group_boundaries(raw_dataset, tmp_path):
    source, _ = raw_dataset
    output = tmp_path / "processed"
    manifest = build_feature_dataset(source, output)
    broken = json.loads(json.dumps(manifest))
    broken["feature_columns"].reverse()
    rewrite_manifest(output / "manifest.json", broken)
    with pytest.raises(ValueError, match="ordering"):
        load_feature_dataset(output)
    broken = json.loads(json.dumps(manifest))
    broken["runs"][0]["run_id"] = "other_run"
    rewrite_manifest(output / "manifest.json", broken)
    with pytest.raises(ValueError, match="annotations"):
        load_feature_dataset(output)
    rewrite_manifest(output / "manifest.json", manifest)
    with (output / "features.npz").open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        load_feature_dataset(output)


def test_cli(raw_dataset, tmp_path):
    source, _ = raw_dataset
    output = tmp_path / "cli"
    command = [sys.executable, "-m", "processing.build_dataset", "--source", str(source), "--output", str(output)]
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    assert "24 rows from 8 runs" in result.stdout
    assert load_feature_dataset(output).X.shape == (24, 11)
    refused = subprocess.run(command, capture_output=True, text=True)
    assert refused.returncode != 0 and "--overwrite" in refused.stderr


def test_older_manifest_defaults_are_recorded(raw_dataset, tmp_path):
    source, manifest = raw_dataset
    del manifest["config"]["processing"]
    manifest["config"]["fusion"] = {"base_weights": manifest["config"]["fusion"]["base_weights"]}
    rewrite_manifest(source / "manifest.json", manifest)
    result = build_feature_dataset(source, tmp_path / "processed")
    assert "processing" in result["config"]
    assert "anomaly_ranges" in result["config"]["fusion"]
    assert "processing" not in result["source"]["manifest"]["config"]
