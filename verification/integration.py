"""Verify four raw-to-output scenarios and saved C++ inference on the host."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np

from dashboard.data import discover_runs, load_dashboard_run, make_snapshot, history_data
from ml.export import compile_header, render_header, verify_parity
from ml.train import load_model_bundle
from pipeline import ActuatorMonitor
from processing.build_dataset import load_feature_dataset
from schema import FAULT_LABELS
from ml.commissioning import dataset_classifier_features

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_system(root=ROOT):
    root = Path(root)
    model_dir = root / "ml/artifacts/commissioned"
    bundle, _ = load_model_bundle(model_dir)
    dataset_dir = root / "data/processed/default"
    dataset = load_feature_dataset(dataset_dir)
    assert digest(dataset_dir / "features.npz") == bundle["dataset_sha256"]
    splits = {name: set(ids) for name, ids in bundle["splits"].items()}
    assert not (splits["train"] & splits["test"] or splits["train"] & splits["validation"]
                or splits["validation"] & splits["test"])
    assert set.union(*splits.values()) == set(dataset.groups)
    header = (root / "embedded/model.h").read_text()
    assert header == render_header(bundle["estimator"]), "saved header is stale"
    scenarios, feature_rows = [], []
    choices = discover_runs(root / "data/raw/default")
    for label in FAULT_LABELS:
        choice = next(choice for choice in choices if choice.run_id == f"{label}_000")
        run = load_dashboard_run(choice, model_dir, commission_simulation_start=True)
        rows = np.stack([result.feature_values for result in run.results])
        stored = dataset.groups == choice.run_id
        np.testing.assert_allclose(rows, dataset.X[stored], rtol=1e-12, atol=1e-12)
        np.testing.assert_array_equal(run.cycles, dataset.arrays["cycle"][stored])
        assert all(r.classification_available for r in run.results)
        assert all(0 <= r.health_score <= 100 for r in run.results)
        for index in (0, run.count // 2, run.count - 1):
            snapshot = make_snapshot(run, index)
            assert snapshot.result is run.results[index]
            assert np.isfinite(snapshot.vibration_amplitude).all()
            assert len(history_data(run, index)["cycle"]) == index + 1
        # Strict JSON is also the transport contract for downstream displays.
        json.dumps([r.to_dict() for r in run.results], allow_nan=False)
        feature_rows.append(np.stack([result.classifier_values for result in run.results]))

        monitor = ActuatorMonitor(bundle)
        missing = np.full(run.vibration.shape[1], np.nan)
        healthy_input = (run.vibration[0], run.current[0], float(run.temperature[0]))
        monitor.commission(*healthy_input)
        sequence = [healthy_input, (missing, healthy_input[1], healthy_input[2]),
                    (missing, missing, np.nan), healthy_input, healthy_input]
        recovered = [monitor.process(*sensors, cycle, cycle * 60)
                     for cycle, sensors in enumerate(sequence)]
        assert not recovered[1].classification_available and recovered[1].health_available
        assert recovered[1].weights["vibration"] == 0
        assert not recovered[2].health_available
        assert recovered[2].rul.status == "CURRENT_HEALTH_UNAVAILABLE"
        assert recovered[3].classification_available and not recovered[3].temperature_slope_available
        assert recovered[4].temperature_slope_available
        json.dumps([r.to_dict() for r in recovered], allow_nan=False)
        monitor.reset()
        assert monitor.process(*healthy_input, 0, 0).to_dict() == run.results[0].to_dict()
        final = run.results[-1]
        scenarios.append({"run_id": choice.run_id, "annotation": label,
                          "archive_sha256": digest(choice.archive), "cycles": run.count,
                          "final_prediction": final.predicted_fault,
                          "final_health": final.health_score, "final_risk": final.risk,
                          "final_rul": final.to_dict()["rul"],
                          "dropout_recovery": "passed"})
    with tempfile.TemporaryDirectory(prefix="actuator-integration-") as work:
        executable = compile_header(header, Path(work))
        parity = verify_parity(bundle["estimator"], executable, np.concatenate(feature_rows))
    evaluation = {}
    model_rows = dataset_classifier_features(dataset, bundle["feature_columns"])
    for name in ("validation", "test"):
        mask = np.isin(dataset.groups, list(splits[name])) & dataset.arrays["classification_ready"]
        evaluation[name] = {"runs": len(splits[name]), "cycles": int(mask.sum()),
                            "accuracy": float(np.mean(bundle["estimator"].predict(model_rows[mask]) == dataset.y[mask]))}
    return {"status": "passed", "scope": "Automated host integration; ESP32 build and interactive Wokwi execution are manual checks",
            "model_sha256": digest(model_dir / "model.joblib"),
            "dataset_sha256": bundle["dataset_sha256"], "header_sha256": digest(root / "embedded/model.h"),
            "scenarios": scenarios, "cpp_parity": parity, "grouped_evaluation": evaluation}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.output and args.output.exists() and not args.overwrite:
        parser.error("output exists; pass --overwrite")
    if args.output and (args.output.is_symlink() or args.output.is_dir()):
        parser.error("output must be a regular file")
    report = verify_system()
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
