"""Stateful end-to-end Python inference from raw sensors through fault and RUL."""
import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from config import validate_config
from ml.health import assess_health
from ml.rul import RULAssessment, estimate_rul
from ml.train import load_model_bundle
from ml.commissioning import (CLASSIFIER_FEATURE_COLUMNS, PREPROCESSING,
                              classifier_features, healthy_reference)
from processing.fusion import extract_and_fuse
from schema import FAULT_LABELS, FEATURE_COLUMNS, SENSOR_NAMES, UNAVAILABLE_FAULT


def _finite_or_none(value):
    value = float(value)
    return value if np.isfinite(value) else None


@dataclass(frozen=True)
class InferenceResult:
    cycle: float
    elapsed_seconds: float
    feature_values: np.ndarray
    predicted_fault: str
    fault_probabilities: dict
    classification_available: bool
    fusion_score: float
    fusion_available: bool
    anomaly_scores: dict
    reliability: dict
    weights: dict
    sensor_usable: dict
    quality_diagnostics: dict
    temperature_slope_available: bool
    health_score: float
    risk: str
    health_available: bool
    rul: RULAssessment
    classifier_values: np.ndarray
    classifier_columns: tuple
    baseline_available: bool

    @property
    def features(self):
        return dict(zip(FEATURE_COLUMNS, self.feature_values.tolist()))

    def to_dict(self):
        """Return strict-JSON-compatible output; unavailable numbers become null."""
        return {
            "cycle": self.cycle,
            "elapsed_seconds": self.elapsed_seconds,
            "prediction": {
                "fault": self.predicted_fault,
                "available": self.classification_available,
                "probabilities": self.fault_probabilities,
                "baseline_available": self.baseline_available,
            },
            "classifier_features": {name: _finite_or_none(value) for name, value in
                                    zip(self.classifier_columns, self.classifier_values)},
            "features": {name: _finite_or_none(value) for name, value in self.features.items()},
            "fusion": {
                "score": _finite_or_none(self.fusion_score),
                "available": self.fusion_available,
                "anomaly_scores": {key: _finite_or_none(value) for key, value in self.anomaly_scores.items()},
                "reliability": self.reliability,
                "weights": self.weights,
                "sensor_usable": self.sensor_usable,
            },
            "quality": {
                **{key: _finite_or_none(value) for key, value in self.quality_diagnostics.items()
                   if key != "temperature_rate_available"},
                "temperature_rate_available": bool(self.quality_diagnostics["temperature_rate_available"]),
                "temperature_slope_available": self.temperature_slope_available,
            },
            "health": {
                "score": _finite_or_none(self.health_score),
                "risk": self.risk,
                "available": self.health_available,
            },
            "rul": {
                "cycles": _finite_or_none(self.rul.rul_cycles),
                "predicted_failure_cycle": _finite_or_none(self.rul.predicted_failure_cycle),
                "available": self.rul.available,
                "status": self.rul.status,
                "trend": self.rul.trend,
                "slope_health_per_cycle": _finite_or_none(self.rul.slope_health_per_cycle),
                "r_squared": _finite_or_none(self.rul.r_squared),
                "samples_used": self.rul.samples_used,
            },
        }


def _scalar(value, name):
    array = np.asarray(value)
    if (array.dtype.kind not in "iuf" or array.ndim != 0
            or not np.isfinite(array) or float(array) < 0):
        raise ValueError(f"{name} must be a finite nonnegative real scalar")
    return float(array)


class ActuatorMonitor:
    """Inference state for exactly one chronological actuator run.

    Construct with a validated model bundle or use `from_artifact`. Calls mutate
    history only after processing succeeds. This class is not thread-safe; use one
    monitor per actuator and serialize calls for that actuator.
    """

    def __init__(self, model_bundle):
        if (not isinstance(model_bundle, dict)
                or model_bundle.get("kind") != "actuator_random_forest"
                or model_bundle.get("feature_columns") not in (list(FEATURE_COLUMNS), list(CLASSIFIER_FEATURE_COLUMNS))
                or model_bundle.get("fault_labels") != list(FAULT_LABELS)):
            raise ValueError("model bundle does not match the canonical pipeline schema")
        estimator = model_bundle.get("estimator")
        if (not hasattr(estimator, "predict") or not hasattr(estimator, "predict_proba")
                or getattr(estimator, "n_features_in_", None) != len(model_bundle["feature_columns"])
                or set(getattr(estimator, "classes_", ())) != set(FAULT_LABELS)):
            raise ValueError("model bundle lacks a compatible fitted classifier")
        self.model = estimator
        self.classifier_columns = tuple(model_bundle["feature_columns"])
        self.requires_baseline = self.classifier_columns == CLASSIFIER_FEATURE_COLUMNS
        if self.requires_baseline and model_bundle.get("preprocessing") != PREPROCESSING:
            raise ValueError("model preprocessing does not match healthy-baseline schema")
        self._healthy_baseline = None
        self.config = validate_config(model_bundle.get("config"))
        self.reset()

    @classmethod
    def from_artifact(cls, directory):
        """Load a trusted local Joblib artifact and create an empty monitor."""
        bundle, _ = load_model_bundle(directory)
        return cls(bundle)

    @property
    def cycles(self):
        return np.asarray(self._cycles, dtype=float)

    @property
    def health_history(self):
        return np.asarray(self._health, dtype=float)

    def reset(self, *, clear_baseline=False):
        self._cycles = []
        self._health = []
        self._previous_temperature = None
        self._previous_elapsed_seconds = None
        if clear_baseline:
            self._healthy_baseline = None

    @property
    def healthy_baseline(self):
        return None if self._healthy_baseline is None else self._healthy_baseline.copy()

    def set_healthy_baseline(self, verified_healthy_feature_rows):
        """Commission from one or more complete, explicitly verified healthy windows.

        The caller establishes physical health. An arbitrary first observation or
        a model's healthy prediction never establishes a reference automatically.
        """
        if self._cycles:
            raise ValueError("reset the monitor before changing its healthy baseline")
        self._healthy_baseline = healthy_reference(verified_healthy_feature_rows)

    def commission(self, vibration, current, temperature):
        """Capture a verified healthy raw window without advancing monitoring."""
        fused, _ = extract_and_fuse(vibration, current, temperature, 0., self.config)
        if len(fused.values) != 1 or not fused.classification_ready[0]:
            raise ValueError("commissioning requires one complete usable healthy sensor window")
        self.set_healthy_baseline(fused.values[0])

    def process(self, vibration, current, temperature, cycle, elapsed_seconds):
        """Process and commit one chronological sensor snapshot."""
        cycle = _scalar(cycle, "cycle")
        elapsed_seconds = _scalar(elapsed_seconds, "elapsed_seconds")
        if self._cycles and cycle <= self._cycles[-1]:
            raise ValueError("cycle must be strictly greater than the previous cycle")
        if (self._previous_elapsed_seconds is not None
                and elapsed_seconds <= self._previous_elapsed_seconds):
            raise ValueError("elapsed_seconds must be strictly greater than the previous timestamp")
        history = {}
        if self._previous_elapsed_seconds is not None:
            history = {
                "previous_temperature": self._previous_temperature,
                "previous_elapsed_seconds": self._previous_elapsed_seconds,
            }
        fused, quality = extract_and_fuse(
            vibration, current, temperature, elapsed_seconds, self.config, **history)
        row = fused.values[0]
        baseline_available = self._healthy_baseline is not None or not self.requires_baseline
        model_row = row.copy()
        if self.requires_baseline:
            model_row = (classifier_features(row, self._healthy_baseline)[0] if baseline_available
                         else np.full(len(self.classifier_columns), np.nan))
        ready = bool(fused.classification_ready[0] and baseline_available and np.isfinite(model_row).all())
        predicted = UNAVAILABLE_FAULT
        probabilities = {}
        if ready:
            predicted = str(self.model.predict(model_row[None, :])[0])
            raw_probabilities = self.model.predict_proba(model_row[None, :])[0]
            probabilities_by_class = dict(zip(self.model.classes_, raw_probabilities))
            probabilities = {label: float(probabilities_by_class[label]) for label in FAULT_LABELS}
            if (predicted not in FAULT_LABELS or not np.isfinite(raw_probabilities).all()
                    or not np.isclose(sum(probabilities.values()), 1.0)):
                raise ValueError("classifier returned invalid prediction output")
        health = assess_health(fused.fusion_score, self.config)
        candidate_cycles = np.asarray([*self._cycles, cycle], dtype=float)
        candidate_health = np.asarray([*self._health, health.health_score[0]], dtype=float)
        rul = estimate_rul(candidate_cycles, candidate_health, self.config)
        temperature_array = np.asarray(temperature)
        if temperature_array.dtype.kind not in "iuf" or temperature_array.ndim != 0:
            raise ValueError("temperature must be a real scalar for one-window inference")
        # Commit only after all processing and prediction checks have succeeded.
        self._cycles.append(cycle)
        self._health.append(float(health.health_score[0]))
        self._previous_temperature = float(temperature_array)
        self._previous_elapsed_seconds = elapsed_seconds
        scalar = lambda values: {name: float(values[name][0]) for name in SENSOR_NAMES}
        diagnostics = {name: (bool(values[0]) if values.dtype.kind == "b" else float(values[0]))
                       for name, values in quality.diagnostics.items()}
        return InferenceResult(
            cycle=cycle, elapsed_seconds=elapsed_seconds, feature_values=row.copy(),
            predicted_fault=predicted, fault_probabilities=probabilities,
            classification_available=ready,
            fusion_score=float(fused.fusion_score[0]), fusion_available=bool(fused.fusion_available[0]),
            anomaly_scores=scalar(fused.anomaly_scores), reliability=scalar(fused.reliability),
            weights=scalar(fused.weights), sensor_usable={name: bool(quality.usable[name][0]) for name in SENSOR_NAMES},
            quality_diagnostics=diagnostics,
            temperature_slope_available=bool(fused.sensor_features.temperature_slope_available[0]),
            health_score=float(health.health_score[0]), risk=str(health.risk[0]),
            health_available=bool(health.available[0]), rul=rul,
            classifier_values=model_row.copy(), classifier_columns=self.classifier_columns,
            baseline_available=baseline_available,
        )

    def process_run(self, vibration, current, temperature, cycles, elapsed_seconds, *, reset=True,
                    verified_healthy_start=False):
        """Process a complete run in order; reset state first by default."""
        vibration, current = np.asarray(vibration), np.asarray(current)
        temperature, cycles, elapsed_seconds = map(np.asarray, (temperature, cycles, elapsed_seconds))
        if (vibration.ndim != 2 or current.shape != vibration.shape
                or any(value.ndim != 1 or len(value) != len(vibration)
                       for value in (temperature, cycles, elapsed_seconds))
                or not len(vibration)):
            raise ValueError("run inputs must contain matching nonempty sensor windows and cycle vectors")
        if reset:
            self.reset(clear_baseline=verified_healthy_start)
        elif verified_healthy_start:
            raise ValueError("commissioning a run start requires reset=True")
        if verified_healthy_start and self.requires_baseline:
            self.commission(vibration[0], current[0], temperature[0])
        return tuple(self.process(vibration[index], current[index], temperature[index],
                                  cycles[index], elapsed_seconds[index])
                     for index in range(len(vibration)))

    def process_archive(self, archive, *, reset=True, commission_simulation_start=False):
        """Process vibration/current/temperature/cycle/time arrays from a raw NPZ."""
        try:
            with np.load(archive, allow_pickle=False) as data:
                inputs = {name: data[name] for name in
                          ("vibration", "current", "temperature", "cycle", "elapsed_seconds")}
                if commission_simulation_start:
                    severity = data["severity"]
                    if severity.ndim != 1 or not len(severity) or severity[0] != 0:
                        raise ValueError("simulator commissioning requires a zero-severity starting window")
        except (OSError, ValueError, KeyError, EOFError) as error:
            raise ValueError(f"cannot read raw sensor archive: {error}") from error
        cycles = inputs.pop("cycle")
        return self.process_run(**inputs, cycles=cycles, reset=reset,
                                verified_healthy_start=commission_simulation_start)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("ml/artifacts/commissioned"))
    parser.add_argument("--commission-simulation-start", action="store_true",
                        help="Explicitly use the simulator's known zero-severity first window as the healthy baseline")
    parser.add_argument("--healthy-baseline", type=Path,
                        help="JSON dictionary of verified healthy raw feature means in the canonical schema")
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    try:
        monitor = ActuatorMonitor.from_artifact(args.model)
        if args.healthy_baseline and args.commission_simulation_start:
            raise ValueError("choose a stored healthy baseline or simulator commissioning, not both")
        if args.healthy_baseline:
            baseline = json.loads(args.healthy_baseline.read_text())
            if not isinstance(baseline, dict) or set(baseline) != set(FEATURE_COLUMNS):
                raise ValueError("healthy baseline JSON must contain exactly the canonical raw feature names")
            monitor.set_healthy_baseline([baseline[name] for name in FEATURE_COLUMNS])
        if monitor.requires_baseline and not (args.healthy_baseline or args.commission_simulation_start):
            raise ValueError("commissioned model requires --healthy-baseline or --commission-simulation-start")
        results = monitor.process_archive(args.archive, commission_simulation_start=args.commission_simulation_start)
        if args.output is None:
            print(json.dumps(results[-1].to_dict(), indent=2, allow_nan=False))
        else:
            if args.output.exists() and not args.overwrite:
                raise FileExistsError(f"{args.output} exists; pass --overwrite explicitly")
            if args.output.is_dir() or args.output.is_symlink():
                raise ValueError("output must be a regular JSON file path")
            args.output.parent.mkdir(parents=True, exist_ok=True)
            payload = {"model": str(args.model.absolute()), "source": str(args.archive.absolute()),
                       "results": [result.to_dict() for result in results]}
            with tempfile.NamedTemporaryFile("w", dir=args.output.parent, prefix=".inference-",
                                             suffix=".json", delete=False, encoding="utf-8") as stream:
                temporary = Path(stream.name)
                json.dump(payload, stream, indent=2, allow_nan=False)
                stream.write("\n")
            os.replace(temporary, args.output)
            print(f"Wrote {len(results)} inference results to {args.output.resolve()}")
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
