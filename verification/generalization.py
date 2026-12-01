"""Evaluate the saved classifiers on additional runs from the same simulator.

No fitting or parameter selection occurs here. A complete zero-severity first
window is an explicitly known healthy reference in this simulation only.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix

from ml.commissioning import classifier_features
from ml.train import load_model_bundle
from processing.fusion import extract_and_fuse
from schema import FAULT_LABELS
from simulation.fault_models import generate_run
from verification.integration import digest

ROOT = Path(__file__).resolve().parents[1]


def verify_generalization(seed=20261011, runs_per_class=4):
    if runs_per_class < 1:
        raise ValueError("runs_per_class must be positive")
    original, _ = load_model_bundle(ROOT / "ml/artifacts/default")
    commissioned, _ = load_model_bundle(ROOT / "ml/artifacts/commissioned")
    for section in ("simulation", "signals", "faults", "corruption", "processing", "fusion"):
        if original["config"][section] != commissioned["config"][section]:
            raise ValueError("comparison requires identical simulation and feature-processing settings")
    seeds = np.random.SeedSequence(seed).spawn(len(FAULT_LABELS) * runs_per_class)
    raw_rows, derived_rows, labels, groups = [], [], [], []
    for label_index, label in enumerate(FAULT_LABELS):
        for index in range(runs_per_class):
            run_id = f"fresh_{label}_{index}"
            run_seed = int(seeds[label_index * runs_per_class + index].generate_state(1, dtype=np.uint64)[0])
            run = generate_run(commissioned["config"], label, run_id, run_seed)
            features, _ = extract_and_fuse(run.vibration, run.current, run.temperature,
                                          run.elapsed_seconds, commissioned["config"])
            if run.severity[0] != 0 or not features.classification_ready.all():
                raise ValueError("fresh evaluation requires complete signals and a known healthy start")
            raw_rows.append(features.values)
            derived_rows.append(classifier_features(features.values, features.values[0]))
            labels.extend([label] * len(run.cycle))
            groups.extend([run_id] * len(run.cycle))
    truth, groups = np.asarray(labels), np.asarray(groups)
    report = {"seed": seed, "runs": len(seeds), "cycles": len(truth),
              "scope": "Additional same-simulator runs; not real-hardware accuracy or an external dataset.",
              "reference_policy": "Explicit complete zero-severity first window per simulated run.",
              "labels": list(FAULT_LABELS)}
    for name, bundle, rows, folder in [("original", original, raw_rows, "default"),
                                       ("commissioned", commissioned, derived_rows, "commissioned")]:
        predicted = bundle["estimator"].predict(np.concatenate(rows))
        report[name] = {"model_sha256": digest(ROOT / f"ml/artifacts/{folder}/model.joblib"),
                        "accuracy": float(accuracy_score(truth, predicted)),
                        "confusion_matrix": confusion_matrix(truth, predicted, labels=FAULT_LABELS).tolist(),
                        "per_run_accuracy": {str(group): float(accuracy_score(truth[groups == group], predicted[groups == group]))
                                             for group in np.unique(groups)}}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--seed", type=int, default=20261011)
    parser.add_argument("--runs-per-class", type=int, default=4)
    args = parser.parse_args()
    if args.output and (args.output.is_symlink() or args.output.is_dir()):
        parser.error("output must be a regular file")
    if args.output and args.output.exists() and not args.overwrite:
        parser.error("output exists; pass --overwrite")
    report = verify_generalization(args.seed, args.runs_per_class)
    result = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result)
    print(result)


if __name__ == "__main__":
    main()
