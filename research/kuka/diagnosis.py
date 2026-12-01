"""Selective diagnosis of the two supported experimental states, not fault causes."""
import math
import numpy as np

STATES = ("HEALTHY_REFERENCE_PHASE", "POST_CRASH_PHASE")


def calibration_quantile(scores, alpha):
    values = np.sort(np.asarray(scores, dtype=float))
    if not len(values) or not np.isfinite(values).all() or not 0 < alpha < 1:
        raise ValueError("finite calibration scores and alpha in (0,1) are required")
    rank = math.ceil((len(values) + 1) * (1 - alpha))
    # No artificial confidence when a calibration class is too small.
    return float(values[rank - 1]) if rank <= len(values) else 1.


class DiagnosticHead:
    def __init__(self, raw_reference, forest):
        if list(forest.classes_) != [0, 1]:
            raise ValueError("this head requires the original two-class forest")
        self.reference, self.forest = raw_reference, forest

    def class_scores(self, values):
        values = np.asarray(values, dtype=float)
        context = values[:, :, [53, 56]]
        normalized = self.reference.transform(values, context)
        # The frozen forest was trained on individual motion rows.
        return self.forest.predict_proba(normalized.reshape(-1, 57)).reshape(-1, 6, 2).mean(axis=1)

    def calibrate(self, values, labels, alpha=.1):
        labels = np.asarray(labels)
        scores = self.class_scores(values)
        if set(labels.tolist()) != {0, 1}:
            raise ValueError("both supported states need separate calibration examples")
        self.alpha = alpha
        self.calibration_counts = [int((labels == cls).sum()) for cls in (0, 1)]
        self.limits = np.array([calibration_quantile(1 - scores[labels == cls, cls], alpha) for cls in (0, 1)])
        return self

    def predict(self, values, quality):
        values, quality = np.asarray(values, dtype=float), np.asarray(quality, dtype=float)
        if values.ndim != 3 or values.shape[1:] != (6, 57) or quality.shape != (len(values), 6, 3):
            raise ValueError("diagnosis requires six canonical motion rows and quality flags")
        usable = np.isfinite(values).all(axis=(1, 2)) & np.isfinite(quality).all(axis=(1, 2)) & (quality == 1).all(axis=(1, 2))
        scores = np.full((len(values), 2), np.nan)
        if usable.any():
            scores[usable] = self.class_scores(values[usable])
        output = []
        for valid, row in zip(usable, scores):
            candidates = [i for i in (0, 1) if valid and 1 - row[i] <= self.limits[i] + 1e-12]
            status = ("SENSOR_INPUT_UNAVAILABLE" if not valid else "SUPPORTED_STATE" if len(candidates) == 1
                      else "UNKNOWN_INPUT_STATE" if not candidates else "AMBIGUOUS_SUPPORTED_STATES")
            output.append({"status": status, "state": STATES[candidates[0]] if len(candidates) == 1 else None,
                           "candidate_states": [STATES[i] for i in candidates],
                           "uncalibrated_class_scores": dict(zip(STATES, row.tolist())) if valid else {},
                           "root_cause_diagnosis": None, "rul": None, "rul_status": "UNVALIDATED_NO_FAILURE_TARGET"})
        return output


def evaluate_diagnosis(predictions, truth):
    truth = np.asarray(truth, dtype=int)
    if len(predictions) != len(truth):
        raise ValueError("prediction/label length mismatch")
    count = len(truth)
    singleton = np.array([p['status'] == 'SUPPORTED_STATE' for p in predictions])
    correct = np.array([p['state'] == STATES[label] for p, label in zip(predictions, truth)])
    return {"records": count, "supported_state_coverage": float(singleton.mean()) if count else None,
            "singleton_correct_records": int(correct.sum()), "singleton_wrong_records": int((singleton & ~correct).sum()),
            "overall_correct_fraction_including_abstentions": float(correct.mean()) if count else None,
            "accuracy_on_singletons": float(correct[singleton].mean()) if singleton.any() else None,
            "candidate_set_contains_documented_state": float(np.mean([STATES[label] in p['candidate_states'] for p,label in zip(predictions,truth)])) if count else None,
            "status_counts": {status: sum(p['status'] == status for p in predictions) for status in
                              ['SUPPORTED_STATE','UNKNOWN_INPUT_STATE','AMBIGUOUS_SUPPORTED_STATES','SENSOR_INPUT_UNAVAILABLE']},
            "per_documented_state": {STATES[label]: {"records": int((truth == label).sum()),
                                                     "correct_singletons": int(correct[truth == label].sum())} for label in (0,1)}}
