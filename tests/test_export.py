import json
import shutil
import subprocess

import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier

from ml.export import (boundary_vectors, compile_header, export_model, render_header,
                       render_firmware_config, run_cpp, verify_parity)
from ml.train import load_model_bundle
from processing.build_dataset import load_feature_dataset
from schema import FAULT_LABELS, FEATURE_COLUMNS


@pytest.fixture(scope="module")
def model():
    return load_model_bundle("ml/artifacts/default")[0]["estimator"]


@pytest.fixture(scope="module")
def rows():
    d = load_feature_dataset("data/processed/default")
    return d.X[d.arrays["classification_ready"]].astype(np.float32)


@pytest.fixture(scope="module")
def executable(model, tmp_path_factory):
    if not shutil.which("c++"):
        pytest.skip("host C++ compiler unavailable; export CLI requires one")
    return compile_header(render_header(model), tmp_path_factory.mktemp("cpp-model"))


def test_all_saved_vectors_and_threshold_paths(model, rows, executable):
    report = verify_parity(model, executable, rows)
    assert report["rows"] == 4800
    assert report["class_mismatches"] == report["tree_leaf_mismatches"] == 0
    boundary, checked = boundary_vectors(model, rows)
    assert checked == sum(np.count_nonzero(t.tree_.feature >= 0) for t in model.estimators_)
    assert len(boundary) == 3 * checked
    assert verify_parity(model, executable, boundary)["class_mismatches"] == 0


def test_header_schema_and_reproducibility(model):
    a = render_header(model)
    assert a == render_header(model)
    for i, name in enumerate(FEATURE_COLUMNS):
        assert f"{name.upper()} = {i}" in a
    for i, name in enumerate(FAULT_LABELS):
        assert f"{name.upper()} = {i}" in a
    assert "kInternalToCanonical[] = {1, 0, 2, 3}" in a


def test_firmware_config_is_generated_from_validated_model_bundle():
    config = load_model_bundle("ml/artifacts/default")[0]["config"]
    header = render_firmware_config(config)
    assert "kCyclesPerRun = 100" in header
    assert "kCycleIntervalSeconds = 60.0" in header
    assert "kMinimumSamples = 5" in header
    assert "kMinimumRSquared = 0.25" in header


def test_nonfinite_inputs_rejected(executable):
    values = np.zeros((3, len(FEATURE_COLUMNS)), dtype=np.float32)
    values[:, -1] = [np.nan, np.inf, -np.inf]
    labels, probabilities, leaves = run_cpp(executable, values)
    assert (labels == -1).all()
    assert np.isnan(probabilities).all()
    assert (leaves == -1).all()


def test_ties_and_probability_averaging(tmp_path):
    if not shutil.which("c++"):
        pytest.skip("C++ compiler unavailable")
    X = np.zeros((4, len(FEATURE_COLUMNS)), dtype=np.float32)
    forest = RandomForestClassifier(n_estimators=3, min_samples_split=10,
                                    bootstrap=False, random_state=42).fit(X, FAULT_LABELS)
    # All trees have uniform root leaves: preserve sklearn internal tie winner.
    executable = compile_header(render_header(forest), tmp_path / "tie")
    labels, _, _ = run_cpp(executable, X)
    assert (labels == FAULT_LABELS.index("bearing_wear")).all()
    verify_parity(forest, executable, X)
    # Two trees vote weakly for bearing; the third votes strongly for healthy.
    # Probability averaging must choose healthy even though majority votes differ.
    for tree, probability in zip(forest.estimators_, ([0.51, 0.49, 0, 0],
                                                    [0.51, 0.49, 0, 0], [0, 1, 0, 0])):
        tree.tree_.value[0, 0] = probability
    executable = compile_header(render_header(forest), tmp_path / "averaging")
    labels, _, _ = run_cpp(executable, X)
    assert (labels == FAULT_LABELS.index("healthy")).all()
    verify_parity(forest, executable, X)


def test_invalid_api_arguments(model, tmp_path):
    if not shutil.which("c++"):
        pytest.skip("C++ compiler unavailable")
    (tmp_path / "model.h").write_text(render_header(model))
    source = tmp_path / "invalid.cpp"
    source.write_text('''
#include "model.h"
#include <cmath>
int main() {
    using namespace actuator_model;
    float x[kFeatureCount] = {};
    double p[kClassCount];
    if (predict(nullptr, kFeatureCount) != kUnavailable) return 1;
    if (predict(x, kFeatureCount-1) != kUnavailable) return 2;
    if (predict_proba(x, kFeatureCount, nullptr)) return 3;
    if (predict_proba(nullptr, kFeatureCount, p)) return 4;
    for (unsigned i = 0; i < kClassCount; ++i) if (!std::isnan(p[i])) return 5;
    return 0;
}
''')
    executable = tmp_path / "invalid"
    subprocess.run(["c++", "-std=c++11", str(source), "-o", str(executable)], check=True, capture_output=True)
    subprocess.run([str(executable)], check=True)


def test_export_publish_and_overwrite_guards(tmp_path):
    if not shutil.which("c++"):
        pytest.skip("C++ compiler unavailable")
    output = tmp_path / "embedded"
    output.mkdir()
    (output / "future-firmware.ino").write_text("// preserve this\n")
    manifest, report = export_model("ml/artifacts/default", "data/processed/default", output)
    assert manifest["host_layout"]["model_table_bytes"] < 65536
    assert report["dataset"]["rows"] == 4800
    assert report["invalid_rows_rejected"] == 3
    assert json.loads((output / "export_manifest.json").read_text()) == manifest
    assert (output / "firmware_config.h").is_file()
    assert (output / "future-firmware.ino").read_text() == "// preserve this\n"
    before = {path.name: path.read_bytes() for path in output.iterdir()}
    with pytest.raises(FileExistsError):
        export_model("ml/artifacts/default", "data/processed/default", output)
    with pytest.raises(ValueError, match="compiler not found"):
        export_model("ml/artifacts/default", "data/processed/default", output,
                     overwrite=True, compiler="missing-actuator-cpp")
    assert {path.name: path.read_bytes() for path in output.iterdir()} == before


def test_unsupported_model_and_mismatched_dataset(tmp_path):
    with pytest.raises(ValueError, match="fitted"):
        render_header(RandomForestClassifier())
    with pytest.raises(ValueError, match="dataset hash"):
        export_model("ml/artifacts/default", "data/processed/smoke", tmp_path / "export")
