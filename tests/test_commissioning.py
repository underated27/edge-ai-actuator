import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from ml.commissioning import (CLASSIFIER_FEATURE_COLUMNS, classifier_features,
                              dataset_classifier_features, healthy_reference)
from ml.train import load_model_bundle
from pipeline import ActuatorMonitor
from processing.build_dataset import load_feature_dataset
from schema import FEATURE_COLUMNS

MODEL = "ml/artifacts/commissioned"
RUN = "data/raw/default/bearing_wear_000.npz"


def run_arrays():
    with np.load(RUN, allow_pickle=False) as data:
        return {name: data[name].copy() for name in data.files}


@pytest.fixture
def monitor():
    return ActuatorMonitor.from_artifact(MODEL)


def test_classifier_requires_explicit_verified_reference(monitor):
    run = run_arrays()
    result = monitor.process(run["vibration"][0], run["current"][0], run["temperature"][0], 0, 0)
    assert not result.classification_available and not result.baseline_available
    assert result.health_available
    assert monitor.healthy_baseline is None
    assert all(value is None for value in result.to_dict()["classifier_features"].values())
    with pytest.raises(ValueError, match="reset"):
        monitor.commission(run["vibration"][0], run["current"][0], run["temperature"][0])
    monitor.reset()
    monitor.commission(run["vibration"][0], run["current"][0], run["temperature"][0])
    assert len(monitor.cycles) == 0
    assert monitor.process(run["vibration"][1], run["current"][1], run["temperature"][1], 1, 60).classification_available


def test_offline_training_and_causal_runtime_share_every_feature(monitor):
    data = load_feature_dataset("data/processed/default")
    transformed = dataset_classifier_features(data, CLASSIFIER_FEATURE_COLUMNS)
    selected = data.groups == "bearing_wear_000"
    results = monitor.process_archive(RUN, commission_simulation_start=True)
    actual = np.stack([r.classifier_values for r in results])
    np.testing.assert_allclose(actual, transformed[selected], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.stack([r.feature_values for r in results]), data.X[selected], rtol=1e-12, atol=1e-12)
    assert [r.predicted_fault for r in results] == monitor.model.predict(actual).tolist()
    assert results[0].classifier_columns == CLASSIFIER_FEATURE_COLUMNS
    json.dumps([r.to_dict() for r in results], allow_nan=False)


def test_future_observations_do_not_change_earlier_rows():
    data = load_feature_dataset("data/processed/default")
    first = dataset_classifier_features(data, CLASSIFIER_FEATURE_COLUMNS)
    group = data.groups[0]
    future = np.flatnonzero(data.groups == group)[-1]
    data.arrays["X"][future, :10] *= 2
    second = dataset_classifier_features(data, CLASSIFIER_FEATURE_COLUMNS)
    np.testing.assert_array_equal(first[:future], second[:future])
    assert not np.array_equal(first[future], second[future])


def test_incomplete_start_cannot_be_replaced_by_later_healthy_measurements():
    data = load_feature_dataset("data/processed/default")
    data.arrays["classification_ready"][0] = False
    with pytest.raises(ValueError, match="healthy start"):
        dataset_classifier_features(data, CLASSIFIER_FEATURE_COLUMNS)


def test_references_average_only_supplied_verified_healthy_windows():
    data = load_feature_dataset("data/processed/default")
    rows = data.X[data.groups == "healthy_000"][:5]
    reference = healthy_reference(rows)
    np.testing.assert_allclose(reference, rows.mean(axis=0))
    values = classifier_features(reference, reference)
    np.testing.assert_allclose(values[0, 11:18], 0, atol=1e-12)
    low, high = reference[4:6]
    assert values[0, 18] == pytest.approx(high / (low + high))
    for bad in [np.zeros(11), np.full(11, np.nan), np.ones(10), np.ones(19), np.ones(11, dtype=bool)]:
        with pytest.raises(ValueError):
            healthy_reference(bad)


def test_dropout_and_reset_do_not_recommission_a_damaged_sensor(monitor):
    run = run_arrays()
    monitor.commission(run["vibration"][0], run["current"][0], run["temperature"][0])
    before = monitor.healthy_baseline
    missing = np.full(1000, np.nan)
    result = monitor.process(missing, run["current"][1], run["temperature"][1], 1, 60)
    assert not result.classification_available and result.baseline_available
    monitor.reset()
    np.testing.assert_array_equal(before, monitor.healthy_baseline)
    returned = monitor.healthy_baseline
    returned[:] = 0
    np.testing.assert_array_equal(before, monitor.healthy_baseline)
    monitor.reset(clear_baseline=True)
    assert monitor.healthy_baseline is None
    with pytest.raises(ValueError, match="usable"):
        monitor.commission(missing, run["current"][1], run["temperature"][1])
    assert monitor.healthy_baseline is None


def test_cli_commissioning_is_explicit_and_schema_named(tmp_path):
    command = [sys.executable, "-m", "pipeline", "--model", MODEL, "--archive", RUN]
    missing = subprocess.run(command, text=True, capture_output=True)
    assert missing.returncode != 0 and "requires --healthy-baseline" in missing.stderr
    commissioned = subprocess.run([*command, "--commission-simulation-start"], check=True, text=True, capture_output=True)
    result = json.loads(commissioned.stdout)
    assert result["prediction"]["baseline_available"] and result["prediction"]["available"]
    assert list(result["classifier_features"]) == list(CLASSIFIER_FEATURE_COLUMNS)
    monitor = ActuatorMonitor.from_artifact(MODEL)
    run = run_arrays()
    monitor.commission(run["vibration"][0], run["current"][0], run["temperature"][0])
    path = tmp_path / "baseline.json"
    path.write_text(json.dumps(dict(zip(FEATURE_COLUMNS, monitor.healthy_baseline.tolist()))))
    stored = subprocess.run([*command, "--healthy-baseline", str(path)], check=True, text=True, capture_output=True)
    assert json.loads(stored.stdout) == result


def test_cpp_measured_transform_matches_python(tmp_path):
    # Independent language/runtime check, including ratios and float32 rounding.
    source = tmp_path / "transform.cpp"
    source.write_text('''#include "model.h"
#include <iostream>
#include <iomanip>
int main() {
    float baseline[actuator_model::kRawFeatureCount];
    float values[actuator_model::kFeatureCount];
    for (unsigned i=0;i<actuator_model::kRawFeatureCount;++i) std::cin >> baseline[i];
    for (unsigned i=0;i<actuator_model::kRawFeatureCount;++i) std::cin >> values[i];
    if (!actuator_model::append_baseline_features(values,baseline)) return 2;
    std::cout << std::setprecision(17);
    for (unsigned i=0;i<actuator_model::kFeatureCount;++i) std::cout << values[i] << " ";
}
''')
    executable = tmp_path / "transform"
    subprocess.run(["c++", "-std=c++11", "-I", str(Path("embedded").resolve()), str(source), "-o", str(executable)],
                   check=True, capture_output=True, text=True)
    data = load_feature_dataset("data/processed/default")
    reference, row = data.X[1200].astype(np.float32), data.X[1299].astype(np.float32)
    inputs = " ".join(format(float(v), ".9g") for v in np.r_[reference, row])
    output = subprocess.run([str(executable)], input=inputs, check=True, text=True, capture_output=True)
    np.testing.assert_array_equal(np.fromstring(output.stdout, sep=" ").astype(np.float32),
                                  classifier_features(row, reference)[0].astype(np.float32))
