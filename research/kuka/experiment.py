"""Frozen-protocol, day-grouped multisensor pilot; no production-model replacement."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import platform

import joblib
import numpy as np
import scipy
import sklearn
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score

from research.kuka.features import GROUPS, ROOT

PROTOCOL = Path(__file__).with_name("protocol.json")
ALARM_EPSILON = 1e-6


def split_records(records):
    splits = {name: [] for name in ("healthy_train", "healthy_calibration", "healthy_test", "event_train", "event_calibration", "event_test")}
    for month in sorted({row["month"] for row in records}):
        indices = [i for i, row in enumerate(records) if row["month"] == month]
        labels = {records[i]["phase"] == 0 for i in indices}
        if len(labels) != 1:
            raise ValueError("This pilot's month-block split requires months with a single documented phase")
        normal = labels.pop()
        if not normal and month != "2023-06":
            splits["event_test"].extend(indices)
            continue
        days = sorted({records[i]["day"] for i in indices})
        if len(days) < 5:
            raise ValueError(f"{month}: at least five recording days are required")
        train_stop = max(1, int(len(days) * .6))
        calibration_stop = max(train_stop + 1, int(len(days) * .8))
        prefix = "healthy" if normal else "event"
        for i in indices:
            day = days.index(records[i]["day"])
            suffix = "train" if day < train_stop else "calibration" if day < calibration_stop else "test"
            splits[f"{prefix}_{suffix}"].append(i)
    return splits


class SensorReference:
    """Train-only robust scaling, optionally correcting for operating temperature."""
    def __init__(self, conditioned=False):
        self.conditioned = conditioned

    def fit(self, values, context):
        if values.ndim != 3 or values.shape[1:] != (6, 57) or not np.isfinite(values).all() or not np.isfinite(context).all():
            raise ValueError("reference requires complete finite healthy fingerprints")
        self.context_mean = context.mean(axis=0)
        self.context_scale = np.maximum(context.std(axis=0), 1.)
        self.coefficients = np.zeros((6, 3, 57))
        residual = values.copy()
        for motion in range(6):
            predictors = np.column_stack([np.ones(len(values)), (context[:, motion] - self.context_mean[motion]) / self.context_scale[motion]])
            if self.conditioned:
                penalty = np.diag([0., 1., 1.])
                self.coefficients[motion, :, :52] = np.linalg.solve(predictors.T @ predictors + penalty, predictors.T @ values[:, motion, :52])
            residual[:, motion] -= predictors @ self.coefficients[motion]
        self.location = np.median(residual, axis=0)
        self.scale = np.maximum(np.quantile(residual, .75, axis=0) - np.quantile(residual, .25, axis=0),
                                np.maximum(abs(self.location) * .05, 1e-5))
        return self

    def transform(self, values, context):
        if self.conditioned and not np.isfinite(context).all():
            raise ValueError("temperature context unavailable")
        normalized = ((context - self.context_mean) / self.context_scale if self.conditioned
                      else np.zeros_like(context))
        predictors = np.concatenate([np.ones((*context.shape[:2], 1)), normalized], axis=2)
        expected = np.einsum("nmc,mcf->nmf", predictors, self.coefficients)
        return (values - expected - self.location) / self.scale


class GlobalReference(SensorReference):
    """Unconditioned control: one healthy reference shared by all motions/speeds."""
    def fit(self, values, context):
        super().fit(values, context)
        flat = values.reshape(-1,57)
        center = np.median(flat,axis=0)
        scale = np.maximum(np.quantile(flat,.75,axis=0)-np.quantile(flat,.25,axis=0),np.maximum(abs(center)*.05,1e-5))
        self.location[:] = center
        self.scale[:] = scale
        return self


def sensor_scores(reference, values, context, *, exclude_control_xy=False):
    z = reference.transform(values, context)
    groups = (GROUPS[0][14:], *GROUPS[1:]) if exclude_control_xy else GROUPS
    scores = np.stack([np.where(np.isfinite(values[:, :, group]).all(axis=2),
                               np.mean(np.minimum(abs(z[:, :, group]), 50.), axis=2),np.nan) for group in groups], axis=2)
    return scores


def fuse(scores, quality, *, reliable=False):
    valid = np.isfinite(quality) & (quality > 0) & np.isfinite(scores)
    weights = np.array([.5, .3, .2]) * np.where(valid, np.clip(quality, 0., 1.), 0.)
    total = weights.sum(axis=2)
    score = np.divide((weights * np.where(valid, scores, 0.)).sum(axis=2), total,
                      out=np.full(total.shape, np.nan), where=total > 0)
    available = valid.sum(axis=2) >= 2 if reliable else valid.all(axis=2)
    return np.where(available, score, np.nan)


def record_scores(motion_scores):
    """A completed six-motion routine is the decision unit, not six independent labels."""
    finite = np.isfinite(motion_scores).all(axis=1)
    return np.where(finite, np.max(motion_scores, axis=1), np.nan)


def predict_scores(bundle, values, quality, context, *, motions=None):
    raw = sensor_scores(bundle["raw_reference"], values, context)
    safe_context = np.where(np.isfinite(context), context, bundle["conditioned_reference"].context_mean)
    conditioned = sensor_scores(bundle["conditioned_reference"], values, safe_context)
    # A missing temperature input cannot be silently replaced to drive correction.
    # Explicitly fall back to the separately fitted unconditioned reference.
    use_correction = (quality[:, :, 2] > 0) & np.isfinite(context).all(axis=2)
    conditioned = np.where(use_correction[:, :, None], conditioned, raw)
    result = {}
    result["global_fusion"] = fuse(sensor_scores(bundle["global_reference"], values, context),quality)
    for i, name in enumerate(("vibration", "current", "temperature")):
        result[name] = np.where(quality[:, :, i] > 0, raw[:, :, i], np.nan)
    result["fixed_fusion"] = fuse(raw, quality)
    result["conditioned_fusion"] = fuse(conditioned, quality)
    result["conditioned_reliable_fusion"] = fuse(conditioned, quality, reliable=True)
    no_xy = sensor_scores(bundle["conditioned_reference"], values, safe_context, exclude_control_xy=True)
    no_xy_raw = sensor_scores(bundle["raw_reference"], values, context, exclude_control_xy=True)
    result["conditioned_reliable_without_control_xy"] = fuse(np.where(use_correction[:, :, None], no_xy, no_xy_raw), quality, reliable=True)
    z = bundle["raw_reference"].transform(values, context)
    finite = np.isfinite(z).all(axis=2) & (quality > 0).all(axis=2)
    prepared = np.nan_to_num(z, nan=0., posinf=50., neginf=-50.).reshape(-1, 57)
    result["isolation_forest"] = np.where(finite, -bundle["isolation_forest"].score_samples(prepared).reshape(values.shape[:2]), np.nan)
    result["random_forest"] = np.where(finite, bundle["random_forest"].predict_proba(prepared)[:, 1].reshape(values.shape[:2]), np.nan)
    return {key: record_scores(value if motions is None else value[:, motions]) for key, value in result.items()}


def metrics(truth, scores, threshold):
    available = np.isfinite(scores)
    y, p = truth[available], scores[available] > threshold + ALARM_EPSILON
    result = {"records": len(truth), "available": int(available.sum()), "coverage": float(available.mean()) if len(truth) else None,
              "threshold": float(threshold), "comparison_margin": ALARM_EPSILON, "healthy_records": int((truth == 0).sum()), "event_records": int((truth == 1).sum())}
    if len(y):
        matrix = confusion_matrix(y, p, labels=[0, 1])
        result.update(accuracy=float(np.mean(y == p)), macro_f1=float(f1_score(y, p, average="macro", labels=[0, 1], zero_division=0)),
                      event_precision=float(precision_score(y, p, zero_division=0)), event_recall=float(recall_score(y, p, zero_division=0)),
                      confusion_matrix=matrix.tolist(), false_alarm_fraction=float(matrix[0, 1] / matrix[0].sum()) if matrix[0].sum() else None)
        if len(np.unique(y)) == 2:
            result["pr_auc_average_precision"] = float(average_precision_score(y, scores[available]))
            result["event_prevalence"] = float(y.mean())
            result["roc_auc"] = float(roc_auc_score(y, scores[available]))
            result["balanced_accuracy"] = float((matrix[0,0] / matrix[0].sum() + matrix[1,1] / matrix[1].sum()) / 2)
    return result


def day_interval(truth, scores, days, threshold, seed=42):
    """Stratified day-block bootstrap; never treats motions as independent trials."""
    if not np.isfinite(scores).all() or len(np.unique(truth)) < 2:
        return None
    rng = np.random.default_rng(seed)
    indices = [[np.flatnonzero((days == day) & (truth == label)) for day in np.unique(days[truth == label])] for label in (0, 1)]
    results = []
    for _ in range(300):
        chosen = np.concatenate([np.concatenate([blocks[j] for j in rng.integers(len(blocks), size=len(blocks))]) for blocks in indices])
        results.append(f1_score(truth[chosen], scores[chosen] > threshold + ALARM_EPSILON, average="macro", labels=[0, 1], zero_division=0))
    return np.quantile(results, [.025, .975]).tolist()


def run(artifact_dir):
    artifact_dir = Path(artifact_dir)
    protocol = json.loads(PROTOCOL.read_text())
    frozen = artifact_dir / "protocol.lock.json"
    if frozen.exists() and json.loads(frozen.read_text()) != protocol:
        raise ValueError("protocol changed; use a new experiment output directory")
    frozen.write_text(json.dumps(protocol, indent=2) + "\n")
    manifest = json.loads((artifact_dir / "feature_manifest.json").read_text())
    if hashlib.sha256((artifact_dir / "features.npz").read_bytes()).hexdigest() != manifest["dataset_sha256"]:
        raise ValueError("feature archive does not match manifest")
    records = manifest["records"]
    healthy_high_rate_days = {row["day"] for row in records if row["phase"] == 0 and row["sample_rates_hz"][0] > 20000}
    if len(healthy_high_rate_days) < protocol["minimum_healthy_high_rate_days"]:
        raise ValueError("Matched healthy 25.6 kHz references are required before training this pilot")
    split = split_records(records)
    htrain, hcal = split["healthy_train"], split["healthy_calibration"]
    supervised = htrain + split["event_train"]
    test = split["healthy_test"] + split["event_test"]
    truth = np.array([row["phase"] != 0 for row in records], dtype=int)
    days = np.array([row["day"] for row in records])
    models, reports = {}, {}
    with np.load(artifact_dir / "features.npz", allow_pickle=False) as arrays:
        for variant, rate in enumerate(manifest["rates"]):
            x = arrays["values"][:, variant].astype(np.float32).astype(float)
            q = arrays["quality"][:, variant]
            c = x[:, :, [53, 56]]
            if not np.isfinite(x).all() or not np.isfinite(c).all() or not (q > 0).all():
                raise ValueError("Clean-source pilot expects complete usable fingerprints; exclusions need explicit protocol changes")
            raw = SensorReference().fit(x[htrain], c[htrain])
            global_reference = GlobalReference().fit(x[htrain], c[htrain])
            conditioned = SensorReference(True).fit(x[htrain], c[htrain])
            z = raw.transform(x, c)
            settings=protocol['forest']
            forest = RandomForestClassifier(n_estimators=settings['trees'], max_depth=settings['max_depth'],
                                             min_samples_leaf=settings['min_samples_leaf'], random_state=protocol['seed'], n_jobs=1)
            forest.fit(z[supervised].reshape(-1, 57), np.repeat(truth[supervised], 6))
            isolation = IsolationForest(n_estimators=protocol['isolation_forest']['trees'],
                                        max_samples=min(protocol['isolation_forest']['max_samples'],len(htrain)*6),
                                        random_state=protocol['seed'], n_jobs=1)
            isolation.fit(z[htrain].reshape(-1, 57))
            bundle = {"raw_reference": raw, "global_reference": global_reference, "conditioned_reference": conditioned, "random_forest": forest, "isolation_forest": isolation}
            scores = predict_scores(bundle, x, q, c)
            thresholds = {name: float(np.quantile(score[hcal], 1-protocol['calibration_false_alarm_target'], method="higher")) for name, score in scores.items()}
            bundle["thresholds"] = thresholds
            models[rate] = bundle
            matched = [i for i in test if records[i]["sample_rates_hz"][0] > 20000]
            slices = {"test_all_rates": test, "test_matched_25_6khz": matched,
                      "test_healthy": split["healthy_test"], "test_june": [i for i in test if records[i]["month"] == "2023-06"],
                      "test_october_2023": [i for i in test if records[i]["month"] == "2023-10"],
                      "test_warm": [i for i in test if c[i, :, 0].mean() >= 39.5],
                      "test_cold": [i for i in test if c[i, :, 0].mean() < 39.5]}
            report = {"slices": {}, "corruptions": {}}
            for name, indices in slices.items():
                report["slices"][name] = {model: metrics(truth[indices], score[indices], thresholds[model]) for model, score in scores.items()}
            for name, score in scores.items():
                report["slices"]["test_matched_25_6khz"][name]["macro_f1_day_bootstrap_95_interval"] = day_interval(truth[matched], score[matched], days[matched], thresholds[name])
            report["speed_views"] = {}
            for offset,speed in enumerate((10,50,100)):
                speed_scores = predict_scores(bundle,x,q,c,motions=[offset,offset+3])
                report["speed_views"][speed] = {model: metrics(truth[test], score[test], thresholds[model]) for model,score in speed_scores.items()}
            normalized_context=(c-conditioned.context_mean)/conditioned.context_scale
            report["temperature_context_outside_training_3std_test_records"] = int((abs(normalized_context[test]).max(axis=(1,2))>3).sum())
            for group, name in enumerate(("vibration", "current", "temperature")):
                damaged_x, damaged_q = x[test].copy(), q[test].copy()
                damaged_x[:, :, GROUPS[group]] = np.nan
                damaged_q[:, :, group] = 0
                corrupted = predict_scores(bundle, damaged_x, damaged_q, c[test])
                report["corruptions"][f"missing_{name}"] = {model: metrics(truth[test], score, thresholds[model]) for model, score in corrupted.items()}
            # Unflagged feature noise is kept distinct from raw-signal corruption.
            noisy = x[test].copy()
            rng = np.random.default_rng(protocol["seed"])
            noisy[:, :, :42] += rng.normal(size=noisy[:, :, :42].shape) * raw.scale[None, :, :42] * 3
            report["corruptions"]["unflagged_vibration_feature_noise"] = {model: metrics(truth[test], score, thresholds[model]) for model, score in predict_scores(bundle, noisy, q[test], c[test]).items()}
            reports[rate] = report
            np.savez_compressed(artifact_dir / f"scores_{rate}.npz", **scores)
    split_ids = {name: [records[i]["record_id"] for i in indices] for name, indices in split.items()}
    (artifact_dir / "split_manifest.json").write_text(json.dumps(split_ids, indent=2) + "\n")
    result = {"protocol": protocol, "protocol_sha256": hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(),
              "training_implementation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "versions": {"python":platform.python_version(),"numpy":np.__version__,"scipy":scipy.__version__,"scikit_learn":sklearn.__version__},
              "feature_archive_sha256": manifest["dataset_sha256"], "records": len(records), "healthy_high_rate_days": len(healthy_high_rate_days),
              "split_counts": {name: len(indices) for name, indices in split.items()},
              "reporting": "Fingerprint-level detection of documented event phases. All unavailable predictions and class denominators are explicit. No physical RUL or cross-robot accuracy claim.",
              "results": reports}
    joblib.dump({"models": models, "manifest": manifest, "protocol": protocol, "splits": split_ids}, artifact_dir / "models.joblib", compress=3)
    (artifact_dir / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"records": len(records), "split_counts": result["split_counts"],
                      "matched_test": {rate: report["slices"]["test_matched_25_6khz"] for rate, report in reports.items()}}, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=ROOT / "research/kuka/artifacts")
    # Serialize classes under their importable module, rather than __main__.
    from research.kuka.experiment import run as library_run
    library_run(parser.parse_args().artifacts)
