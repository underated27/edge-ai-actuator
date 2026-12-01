"""Validated, UI-independent data preparation for the Streamlit dashboard."""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from pipeline import ActuatorMonitor, InferenceResult
from processing.filters import filter_vibration
from processing.fft import compute_spectrum
from schema import FAULT_LABELS, SENSOR_NAMES


class DashboardDataError(ValueError):
    """A dashboard source or selection cannot be loaded safely."""


@dataclass(frozen=True)
class RunChoice:
    run_id: str
    fault: str
    archive: Path


@dataclass(frozen=True)
class DashboardRun:
    choice: RunChoice
    vibration: np.ndarray
    current: np.ndarray
    temperature: np.ndarray
    cycles: np.ndarray
    elapsed_seconds: np.ndarray
    severity: np.ndarray
    results: tuple[InferenceResult, ...]
    config: dict

    @property
    def count(self):
        return len(self.cycles)


@dataclass(frozen=True)
class DashboardSnapshot:
    index: int
    sample_time_seconds: np.ndarray
    vibration: np.ndarray
    filtered_vibration: np.ndarray
    current: np.ndarray
    frequency_hz: np.ndarray
    vibration_amplitude: np.ndarray
    result: InferenceResult


def discover_runs(directory):
    """Read a generated raw manifest and return canonical, path-safe choices."""
    directory = Path(directory)
    manifest_path = directory / "manifest.json"
    if directory.is_symlink() or not directory.is_dir() or not manifest_path.is_file():
        raise DashboardDataError("dataset directory must contain a manifest.json file")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        runs = manifest["runs"]
    except (OSError, UnicodeError, json.JSONDecodeError, KeyError, TypeError) as error:
        raise DashboardDataError(f"cannot read dataset manifest: {error}") from error
    if manifest.get("format_version") != 1 or not isinstance(runs, list) or not runs:
        raise DashboardDataError("unsupported or empty dataset manifest")
    choices = []
    seen = set()
    for entry in runs:
        try:
            run_id, fault, archive_name = entry["run_id"], entry["fault"], entry["archive"]
        except (KeyError, TypeError) as error:
            raise DashboardDataError("manifest run entry is incomplete") from error
        if (not isinstance(run_id, str) or not run_id or run_id in seen
                or fault not in FAULT_LABELS or not isinstance(archive_name, str)
                or Path(archive_name).name != archive_name or not archive_name.endswith(".npz")):
            raise DashboardDataError("manifest contains an invalid run entry")
        archive = directory / archive_name
        if archive.is_symlink() or not archive.is_file():
            raise DashboardDataError(f"run archive is missing or unsafe: {archive_name}")
        seen.add(run_id)
        choices.append(RunChoice(run_id, fault, archive))
    order = {label: index for index, label in enumerate(FAULT_LABELS)}
    return tuple(sorted(choices, key=lambda choice: (order[choice.fault], choice.run_id)))


def load_dashboard_run(choice, model_directory, *, commission_simulation_start=False):
    """Load one archive and replay it through the causal Python monitor."""
    if not isinstance(choice, RunChoice):
        raise DashboardDataError("choice must come from discover_runs")
    try:
        monitor = ActuatorMonitor.from_artifact(model_directory)
    except (OSError, ValueError) as error:
        raise DashboardDataError(f"cannot load model: {error}") from error
    required = ("vibration", "current", "temperature", "cycle", "elapsed_seconds", "severity")
    try:
        with np.load(choice.archive, allow_pickle=False) as archive:
            arrays = {name: archive[name].copy() for name in required}
    except (OSError, ValueError, KeyError, EOFError) as error:
        raise DashboardDataError(f"cannot read run archive: {error}") from error
    if any(value.dtype.kind not in "iuf" for value in arrays.values()):
        raise DashboardDataError("run arrays must be real numeric values")
    vibration, current = arrays["vibration"], arrays["current"]
    temperature, cycles = arrays["temperature"], arrays["cycle"]
    elapsed, severity = arrays["elapsed_seconds"], arrays["severity"]
    count = len(cycles) if cycles.ndim == 1 else 0
    if (vibration.ndim != 2 or current.shape != vibration.shape or not count
            or vibration.shape[0] != count
            or any(value.shape != (count,) for value in (temperature, cycles, elapsed, severity))):
        raise DashboardDataError("run archive contains inconsistent array shapes")
    if (not np.isfinite(cycles).all() or not np.isfinite(elapsed).all()
            or not np.isfinite(severity).all() or (np.diff(cycles) <= 0).any()
            or (np.diff(elapsed) <= 0).any() or ((severity < 0) | (severity > 1)).any()):
        raise DashboardDataError("run annotations are invalid")
    try:
        if commission_simulation_start and severity[0] != 0:
            raise ValueError("simulation commissioning requires a known zero-severity first window")
        results = monitor.process_run(vibration, current, temperature, cycles, elapsed,
                                      verified_healthy_start=commission_simulation_start)
    except ValueError as error:
        raise DashboardDataError(f"run inference failed: {error}") from error
    return DashboardRun(choice, vibration, current, temperature, cycles, elapsed,
                        severity, results, monitor.config)


def make_snapshot(run, index):
    """Prepare the waveform and diagnostic spectrum for one selected cycle."""
    if not isinstance(run, DashboardRun) or isinstance(index, bool) or not isinstance(index, (int, np.integer)):
        raise DashboardDataError("snapshot index must be an integer for a dashboard run")
    index = int(index)
    if not 0 <= index < run.count:
        raise DashboardDataError("snapshot index is outside the run")
    vibration = run.vibration[index]
    if np.isfinite(vibration).all():
        filtered = filter_vibration(vibration, run.config)
        spectrum = compute_spectrum(
            filtered, run.config["simulation"]["sample_rate_hz"],
            **run.config["processing"]["fft"],
        )
        frequency, amplitude = spectrum.frequency_hz, spectrum.amplitude
    else:
        filtered = np.full(vibration.shape, np.nan)
        frequency = np.fft.rfftfreq(len(vibration), d=1 / run.config["simulation"]["sample_rate_hz"])
        amplitude = np.full(frequency.shape, np.nan)
    sample_time = np.arange(len(vibration), dtype=float) / run.config["simulation"]["sample_rate_hz"]
    return DashboardSnapshot(index, sample_time, vibration.copy(), filtered,
                             run.current[index].copy(), frequency, amplitude,
                             run.results[index])


def history_data(run, index):
    """Return causal chart arrays through and including the selected cycle."""
    if not isinstance(run, DashboardRun) or isinstance(index, bool) or not isinstance(index, (int, np.integer)):
        raise DashboardDataError("history index must be an integer for a dashboard run")
    index = int(index)
    if not 0 <= index < run.count:
        raise DashboardDataError("history index is outside the run")
    results = run.results[:index + 1]
    return {
        "cycle": run.cycles[:index + 1].copy(),
        "health_score": np.asarray([result.health_score for result in results]),
        "failure_threshold": np.full(index + 1, run.config["rul"]["failure_health"], dtype=float),
        "fusion_score": np.asarray([result.fusion_score for result in results]),
        **{f"{name}_weight": np.asarray([result.weights[name] for result in results])
           for name in SENSOR_NAMES},
    }
