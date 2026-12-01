"""Run with: streamlit run dashboard/app.py"""
from pathlib import Path
import sys

# Streamlit's script entry point may put only dashboard/ on the import path.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from dashboard.data import DashboardDataError, discover_runs, history_data, load_dashboard_run, make_snapshot
from schema import FAULT_LABELS, FEATURE_COLUMNS


def _display_value(value, digits=1, suffix=""):
    return f"{value:.{digits}f}{suffix}" if np.isfinite(value) else "Unavailable"


def main():
    import pandas as pd
    import streamlit as st

    st.set_page_config(page_title="Edge-AI Actuator Monitor", page_icon="⚙️", layout="wide")
    st.title("Edge-AI Robotic Actuator Monitor")
    st.caption("Synthetic course-project data · one-second snapshots every 60 seconds · RUL in cycles")

    datasets = sorted(path for path in (ROOT / "data" / "raw").iterdir()
                      if path.is_dir() and (path / "manifest.json").is_file())
    if not datasets:
        st.error("No generated raw dataset was found. Run `python -m simulation.generate_dataset` first.")
        st.stop()
    dataset = st.sidebar.selectbox("Dataset", datasets,
                                   format_func=lambda path: path.name)
    condition = st.sidebar.selectbox("Condition", ["all", *FAULT_LABELS])
    model_name = st.sidebar.selectbox("Model", ["commissioned", "default"],
        format_func=lambda name: "Healthy-baseline model" if name == "commissioned" else "Original comparison model")
    use_healthy_start = st.sidebar.checkbox("Use simulator's known healthy start", value=True)
    st.sidebar.caption("For real measurements, use a verified healthy commissioning reference.")
    try:
        choices = discover_runs(dataset)
    except DashboardDataError as error:
        st.error(str(error)); st.stop()
    visible = [choice for choice in choices if condition == "all" or choice.fault == condition]
    if not visible:
        st.info("This dataset has no runs for the selected condition.")
        st.stop()
    choice = st.sidebar.selectbox("Run", visible,
                                  format_func=lambda item: f"{item.fault} · {item.run_id}")

    @st.cache_data(show_spinner="Running the causal inference timeline…")
    def cached_run(archive_path, run_id, fault, model_path, source_versions, use_baseline):
        from dashboard.data import RunChoice
        return load_dashboard_run(RunChoice(run_id, fault, Path(archive_path)), Path(model_path),
                                  commission_simulation_start=use_baseline)

    try:
        model_path = ROOT / "ml" / "artifacts" / model_name
        # Include source file versions in the cache key when generation/training replaces files.
        sources = (choice.archive, model_path / "model.joblib", model_path / "training_manifest.json",
                   ROOT / "config/system.yaml")
        versions = tuple((path.stat().st_mtime_ns, path.stat().st_size) for path in sources)
        run = cached_run(str(choice.archive), choice.run_id, choice.fault,
                         str(model_path), versions, use_healthy_start and model_name == "commissioned")
    except (DashboardDataError, OSError) as error:
        st.error(str(error)); st.stop()
    index = st.sidebar.slider("Cycle", 0, run.count - 1, run.count - 1)
    snapshot = make_snapshot(run, index)
    history = history_data(run, index)
    result = snapshot.result

    st.sidebar.caption(f"Elapsed: {result.elapsed_seconds / 60:.1f} min · simulation severity: {run.severity[index]:.2f}")
    st.sidebar.caption("Fault and severity are annotations for evaluation only; inference does not read them.")

    metric_columns = st.columns(4)
    metric_columns[0].metric("Predicted fault", result.predicted_fault)
    metric_columns[1].metric("Health", _display_value(result.health_score, 1, "%"))
    metric_columns[2].metric("Risk", result.risk)
    rul_text = (_display_value(result.rul.rul_cycles, 1, " cycles")
                if result.rul.available else "Unavailable")
    metric_columns[3].metric("Remaining useful life", rul_text)
    st.caption(f"RUL status: {result.rul.status} · trend: {result.rul.trend} · "
               f"ground-truth condition: {choice.fault}")
    st.caption(f"Health slope per cycle: {_display_value(result.rul.slope_health_per_cycle, 4)} · "
               f"Fit R²: {_display_value(result.rul.r_squared, 3)} · "
               f"History samples: {result.rul.samples_used}")
    if not result.baseline_available:
        st.warning("Fault classification needs a verified healthy baseline. Health and trend monitoring remain available.")
    elif not result.classification_available:
        st.warning("Fault classification is unavailable because one or more sensor feature groups are unusable.")
    elif result.predicted_fault != choice.fault:
        st.info("Prediction differs from the simulation annotation at this cycle. Early fault windows can be indistinguishable from healthy operation.")

    probability_frame = pd.DataFrame(
        {"probability": [result.fault_probabilities.get(label, np.nan) for label in FAULT_LABELS]},
        index=list(FAULT_LABELS),
    )
    left, right = st.columns(2)
    with left:
        st.subheader("Fault probabilities")
        probability_frame.index.name = "condition"
        st.bar_chart(probability_frame)
    with right:
        st.subheader("Adaptive fusion weights")
        weights = pd.DataFrame({name.replace("_weight", ""): values
                                for name, values in history.items() if name.endswith("_weight")},
                               index=history["cycle"])
        weights.index.name = "cycle"
        st.line_chart(weights)

    st.subheader("Health and failure threshold")
    health_frame = pd.DataFrame(
        {"health": history["health_score"], "failure threshold": history["failure_threshold"]},
        index=history["cycle"],
    )
    health_frame.index.name = "cycle"
    st.line_chart(health_frame)

    waveform_column, spectrum_column = st.columns(2)
    with waveform_column:
        st.subheader("Vibration waveform")
        waveform = pd.DataFrame({"raw": snapshot.vibration,
                                 "filtered": snapshot.filtered_vibration},
                                index=snapshot.sample_time_seconds)
        waveform.index.name = "time_seconds"
        st.line_chart(waveform)
    with spectrum_column:
        st.subheader("Filtered vibration FFT")
        spectrum = pd.DataFrame({"amplitude": snapshot.vibration_amplitude},
                                index=snapshot.frequency_hz)
        spectrum.index.name = "frequency_hz"
        st.line_chart(spectrum)

    with st.expander("Sensor and model details"):
        sensor_columns = st.columns(3)
        sensor_columns[0].metric("Current RMS", _display_value(result.features['current_rms'], 3, " A"))
        sensor_columns[1].metric("Temperature", _display_value(result.features['temperature'], 2, " °C"))
        sensor_columns[2].metric("Fusion score", _display_value(result.fusion_score, 3))
        st.write("Sensor reliability", result.reliability)
        st.write("Sensor usability", result.sensor_usable)
        feature_frame = pd.DataFrame(
            {"feature": FEATURE_COLUMNS,
             "value": [result.features[name] for name in FEATURE_COLUMNS]},
        )
        st.dataframe(feature_frame, hide_index=True, width="stretch")
        if len(result.classifier_columns) > len(FEATURE_COLUMNS):
            st.write("Classifier measurements relative to the healthy reference")
            st.dataframe(pd.DataFrame({"feature": result.classifier_columns[len(FEATURE_COLUMNS):],
                                      "value": result.classifier_values[len(FEATURE_COLUMNS):]}),
                         hide_index=True, width="stretch")

    st.caption("Illustrative synthetic signals and projections; not calibrated industrial diagnostics or a maintenance guarantee.")


if __name__ == "__main__":
    main()
