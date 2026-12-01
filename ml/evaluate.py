"""Deterministic classifier metrics with canonical fault and feature ordering."""
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, precision_recall_fscore_support)

from schema import FAULT_LABELS, FEATURE_COLUMNS
from ml.commissioning import model_feature_columns


def evaluate_classifier(estimator, X, y):
    """Evaluate nonempty finite rows and return JSON-safe metrics.

    Metrics are window-level. Canonical labels are always present in the report,
    including classes with no predicted samples. Zero divisions are reported as 0.
    """
    X, y = np.asarray(X), np.asarray(y)
    columns = model_feature_columns(estimator)
    if X.ndim != 2 or X.shape[1] != len(columns) or len(X) == 0:
        raise ValueError("X must be a nonempty canonical feature matrix")
    if y.ndim != 1 or len(y) != len(X) or not np.isin(y, FAULT_LABELS).all():
        raise ValueError("y must contain one canonical fault label per row")
    if not np.isfinite(X).all():
        raise ValueError("evaluation features must be finite")
    predictions = estimator.predict(X)
    if not np.isin(predictions, FAULT_LABELS).all():
        raise ValueError("classifier produced an unknown fault label")
    precision, recall, f1, support = precision_recall_fscore_support(
        y, predictions, labels=FAULT_LABELS, zero_division=0)
    report = classification_report(y, predictions, labels=FAULT_LABELS,
                                   output_dict=True, zero_division=0)
    matrix = confusion_matrix(y, predictions, labels=FAULT_LABELS)
    return {
        "row_count": int(len(y)),
        "accuracy": float(accuracy_score(y, predictions)),
        "per_class": {
            label: {"precision": float(precision[i]), "recall": float(recall[i]),
                    "f1": float(f1[i]), "support": int(support[i])}
            for i, label in enumerate(FAULT_LABELS)
        },
        "macro_average": {name: float(report["macro avg"][name])
                          for name in ("precision", "recall", "f1-score")},
        "weighted_average": {name: float(report["weighted avg"][name])
                             for name in ("precision", "recall", "f1-score")},
        "confusion_matrix": matrix.tolist(),
        "confusion_matrix_labels": list(FAULT_LABELS),
        "predictions": predictions.tolist(),
    }


def feature_importance(estimator):
    columns = model_feature_columns(estimator)
    values = np.asarray(getattr(estimator, "feature_importances_", None))
    if values.shape != (len(columns),) or not np.isfinite(values).all():
        raise ValueError("classifier lacks canonical finite feature importances")
    return [{"feature": name, "importance": float(value), "rank": rank}
            for rank, (name, value) in enumerate(
                sorted(zip(columns, values), key=lambda item: (-item[1], item[0])), start=1)]


def write_evaluation(output, evaluations, importance):
    """Write metrics and reviewable CSV tables into an existing artifact directory."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(
        json.dumps({"partitions": evaluations, "feature_importance": importance}, indent=2) + "\n",
        encoding="utf-8")
    with (output / "feature_importance.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=("rank", "feature", "importance"))
        writer.writeheader()
        writer.writerows(importance)
    for partition, metrics in evaluations.items():
        with (output / f"confusion_matrix_{partition}.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["actual\\predicted", *FAULT_LABELS])
            for label, row in zip(FAULT_LABELS, metrics["confusion_matrix"]):
                writer.writerow([label, *row])
