from verification.integration import verify_system
from schema import FAULT_LABELS

import numpy as np
from dashboard.data import RunChoice, load_dashboard_run


def test_four_scenarios_raw_storage_dashboard_cpp_and_recovery():
    report = verify_system()
    assert report["status"] == "passed"
    assert [row["annotation"] for row in report["scenarios"]] == list(FAULT_LABELS)
    assert report["cpp_parity"]["rows"] == 400
    assert report["cpp_parity"]["class_mismatches"] == 0
    assert report["grouped_evaluation"]["test"]["runs"] == 8


def test_dashboard_annotations_do_not_change_inference(tmp_path):
    with np.load("data/raw/default/imbalance_000.npz", allow_pickle=False) as raw:
        arrays = {name: raw[name][:5] for name in raw.files}
    path = tmp_path / "replay.npz"
    np.savez_compressed(path, **arrays)
    first = load_dashboard_run(RunChoice("same", "imbalance", path), "ml/artifacts/default")
    arrays["severity"] = 1 - arrays["severity"]
    np.savez_compressed(path, **arrays)
    second = load_dashboard_run(RunChoice("same", "healthy", path), "ml/artifacts/default")
    assert [r.to_dict() for r in first.results] == [r.to_dict() for r in second.results]
