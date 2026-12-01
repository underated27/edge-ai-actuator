import subprocess
import json
from pathlib import Path

import numpy as np
import pytest

from ml.health import assess_health
from ml.rul import estimate_rul_timeline
from ml.train import load_model_bundle
from schema import FAULT_LABELS, FEATURE_COLUMNS
from ml.commissioning import CLASSIFIER_FEATURE_COLUMNS, classifier_features

MODEL_COLUMNS = CLASSIFIER_FEATURE_COLUMNS
COUNT = len(MODEL_COLUMNS)
FAULT_INDEX = 2 + COUNT
HEALTH_INDEX = FAULT_INDEX + 5


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tests" / "cpp" / "firmware_host.cpp"


@pytest.fixture(scope="module")
def firmware_executable(tmp_path_factory):
    output = tmp_path_factory.mktemp("firmware") / "firmware_host"
    command = ["c++", "-std=c++11", "-O2", "-fno-fast-math", "-ffp-contract=off",
               "-Wall", "-Wextra", "-Werror", "-I", str(ROOT / "embedded"),
               str(SOURCE), "-o", str(output)]
    try:
        subprocess.run(command, check=True, capture_output=True, text=True, timeout=120)
    except FileNotFoundError:
        pytest.skip("a C++11 host compiler is required for firmware parity")
    return output


def _rows(executable):
    process = subprocess.run([str(executable)], check=True, capture_output=True,
                             text=True, timeout=120)
    rows = [line.split("\t") for line in process.stdout.splitlines()]
    assert len(rows) == 4 * 100 and all(len(row) == 16 + COUNT for row in rows)
    return rows


def test_firmware_schema_and_invalid_input(firmware_executable):
    schema = subprocess.run([str(firmware_executable), "--schema"], check=True,
                            capture_output=True, text=True).stdout.strip().split("\t")
    assert schema == list(MODEL_COLUMNS)
    invalid = subprocess.run([str(firmware_executable), "--invalid"], check=True,
                             capture_output=True, text=True).stdout.strip()
    assert invalid == "11111"


def test_all_wokwi_scenarios_match_python_pipeline(firmware_executable):
    bundle, _ = load_model_bundle(ROOT / "ml" / "artifacts" / "commissioned")
    model, config = bundle["estimator"], bundle["config"]
    rows = _rows(firmware_executable)
    features = np.asarray([[float(value) for value in row[2:FAULT_INDEX]] for row in rows], dtype=np.float32)
    predicted = np.asarray([int(row[FAULT_INDEX]) for row in rows])
    probabilities = np.asarray([[float(value) for value in row[FAULT_INDEX+1:HEALTH_INDEX]] for row in rows])
    expected_labels = model.predict(features)
    expected_predictions = np.asarray([FAULT_LABELS.index(label) for label in expected_labels])
    by_class = {label: index for index, label in enumerate(model.classes_)}
    expected_probabilities = model.predict_proba(features)[:, [by_class[label] for label in FAULT_LABELS]]
    np.testing.assert_array_equal(predicted, expected_predictions)
    np.testing.assert_allclose(probabilities, expected_probabilities, rtol=0, atol=1e-12)

    for scenario in range(4):
        subset = rows[scenario * 100:(scenario + 1) * 100]
        scenario_features = features[scenario * 100:(scenario + 1) * 100]
        cycles = np.arange(100, dtype=float)
        expected_features = classifier_features(scenario_features[:, :11], scenario_features[0, :11]).astype(np.float32)
        np.testing.assert_allclose(scenario_features, expected_features, rtol=1e-6, atol=1e-6)
        health = assess_health(scenario_features[:, FEATURE_COLUMNS.index("fusion_score")], config)
        timeline = estimate_rul_timeline(cycles, health.health_score, config)
        np.testing.assert_allclose([float(row[HEALTH_INDEX]) for row in subset], health.health_score,
                                   rtol=0, atol=1e-12)
        assert [row[HEALTH_INDEX+1] for row in subset] == health.risk.tolist()
        assert [row[HEALTH_INDEX+2] for row in subset] == timeline.trend.tolist()
        assert [row[HEALTH_INDEX+3] for row in subset] == timeline.status.tolist()
        np.testing.assert_allclose([float(row[HEALTH_INDEX+4]) for row in subset],
                                   timeline.slope_health_per_cycle, rtol=0, atol=2e-12,
                                   equal_nan=True)
        np.testing.assert_allclose([float(row[HEALTH_INDEX+5]) for row in subset], timeline.r_squared,
                                   rtol=0, atol=2e-10, equal_nan=True)
        np.testing.assert_allclose([float(row[HEALTH_INDEX+6]) for row in subset],
                                   timeline.predicted_failure_cycle, rtol=0, atol=2e-10,
                                   equal_nan=True)
        np.testing.assert_allclose([float(row[HEALTH_INDEX+7]) for row in subset], timeline.rul_cycles,
                                   rtol=0, atol=2e-10, equal_nan=True)
        np.testing.assert_array_equal([int(row[HEALTH_INDEX+8]) for row in subset], timeline.samples_used)


def test_scenario_endpoints_and_expected_demonstration(firmware_executable):
    rows = _rows(firmware_executable)
    for scenario, label in enumerate(FAULT_LABELS):
        subset = rows[scenario * 100:(scenario + 1) * 100]
        assert subset[0][0:2] == [str(scenario), "0"]
        assert subset[-1][0:2] == [str(scenario), "99"]
        assert FAULT_LABELS[int(subset[-1][FAULT_INDEX])] == label
    healthy = rows[:100]
    assert {row[HEALTH_INDEX+1] for row in healthy} == {"LOW"}
    assert float(healthy[-1][HEALTH_INDEX]) > 90
    for scenario in range(1, 4):
        assert float(rows[(scenario + 1) * 100 - 1][HEALTH_INDEX]) < 50


def test_manual_sensor_adapter_preserves_schema_and_maps_live_inputs(firmware_executable):
    output = subprocess.run([str(firmware_executable), "--manual"], check=True,
                            capture_output=True, text=True).stdout.splitlines()
    rows = [line.split("\t") for line in output]
    assert len(rows) == 4 and all(len(row) == 1 + COUNT for row in rows)
    values = np.asarray([[float(value) for value in row[1:]] for row in rows])
    index = {name: FEATURE_COLUMNS.index(name) for name in FEATURE_COLUMNS}

    np.testing.assert_allclose(values[:, index["vib_rms"]], 0.305, atol=1e-6)
    np.testing.assert_allclose(values[:, index["vib_peak"]],
                               values[:, index["vib_rms"]] * values[:, index["crest_factor"]],
                               rtol=0, atol=1e-6)
    np.testing.assert_allclose(values[:, index["current_mean"]], 1.5, atol=1e-6)
    assert np.all(values[:, index["current_rms"]] >= values[:, index["current_mean"]])
    np.testing.assert_allclose(values[:, index["temperature"]], 42.0, atol=1e-6)
    np.testing.assert_allclose(values[:, index["temperature_slope"]], 0.1, atol=1e-6)
    assert len(set(values[:, index["dominant_frequency"]])) > 1

    vibration_anomaly = np.maximum(
        np.clip((values[:, index["vib_rms"]] - 0.1) / 0.3, 0, 1),
        np.clip((values[:, index["high_band_energy"]] - 0.001) / 0.039, 0, 1),
    )
    current_anomaly = np.clip((values[:, index["current_rms"]] - 1.25) / 0.55, 0, 1)
    temperature_anomaly = np.maximum(
        np.clip((values[:, index["temperature"]] - 35.0) / 15.0, 0, 1),
        np.clip((values[:, index["temperature_slope"]] - 0.002) / 0.023, 0, 1),
    )
    expected_fusion = 0.5 * vibration_anomaly + 0.3 * current_anomaly + 0.2 * temperature_anomaly
    np.testing.assert_allclose(values[:, index["fusion_score"]], expected_fusion,
                               rtol=0, atol=2e-6)


def test_wokwi_project_files_declare_esp32_build():
    platformio = (ROOT / "platformio.ini").read_text(encoding="utf-8")
    wokwi = (ROOT / "wokwi.toml").read_text(encoding="utf-8")
    diagram_text = (ROOT / "diagram.json").read_text(encoding="utf-8")
    diagram = json.loads(diagram_text)
    assert "board = esp32dev" in platformio and "src_dir = embedded" in platformio
    assert "LiquidCrystal_I2C" in platformio
    assert ".pio/build/esp32dev/firmware.bin" in wokwi
    assert any(part["type"] == "board-esp32-devkit-v1" for part in diagram["parts"])
    assert any(part["type"] == "wokwi-lcd2004" for part in diagram["parts"])
    assert sum(part["type"] == "wokwi-potentiometer" for part in diagram["parts"]) == 3
    endpoints = {connection[0] for connection in diagram["connections"]}
    assert all(f"esp:D{pin}" in endpoints for pin in (25, 26, 27))
    assert all(f"esp:D{pin}" in endpoints for pin in (21, 22))
    assert all(f"esp:D{pin}" in endpoints for pin in (32, 33, 34))
    assert ["esp:TX0", "$serialMonitor:RX"] in [connection[:2] for connection in diagram["connections"]]
    assert ["esp:RX0", "$serialMonitor:TX"] in [connection[:2] for connection in diagram["connections"]]


def test_arduino_sketch_compiles_with_minimal_host_api(tmp_path):
    output = tmp_path / "actuator_monitor.o"
    command = ["c++", "-x", "c++", "-std=c++11", "-fno-fast-math", "-ffp-contract=off",
               "-Wall", "-Wextra", "-Werror", "-I", str(ROOT / "tests" / "cpp"),
               "-I", str(ROOT / "embedded"), "-c",
               str(ROOT / "embedded" / "actuator_monitor.ino"), "-o", str(output)]
    try:
        subprocess.run(command, check=True, capture_output=True, text=True, timeout=120)
    except FileNotFoundError:
        pytest.skip("a C++11 host compiler is required for sketch syntax verification")
    assert output.stat().st_size > 0
