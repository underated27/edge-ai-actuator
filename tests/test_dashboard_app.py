import pytest
from pathlib import Path


streamlit_testing = pytest.importorskip("streamlit.testing.v1")


def test_streamlit_dashboard_renders_default_run_without_exceptions():
    script = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"
    app = streamlit_testing.AppTest.from_file(script, default_timeout=30).run()
    assert not app.exception
    assert [title.value for title in app.title] == ["Edge-AI Robotic Actuator Monitor"]
    metrics = {metric.label: metric.value for metric in app.metric}
    assert metrics["Predicted fault"] == "healthy"
    assert metrics["Risk"] == "LOW"
    assert metrics["Health"].endswith("%")
    assert "Remaining useful life" in metrics
    assert [widget.label for widget in app.selectbox] == ["Dataset", "Condition", "Model", "Run"]
    assert app.slider[0].label == "Cycle" and app.slider[0].value == 99


def test_dashboard_switches_all_conditions_and_causal_cycles():
    from schema import FAULT_LABELS
    script = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"
    app = streamlit_testing.AppTest.from_file(script, default_timeout=30).run()
    for label in FAULT_LABELS:
        app.selectbox[1].select(label).run()
        assert not app.exception
        app.slider[0].set_value(99).run()
        assert not app.exception
        assert app.metric[0].value == label
        app.slider[0].set_value(0).run()
        assert not app.exception
        assert app.metric[3].value == "Unavailable"
        assert any("INSUFFICIENT_DATA" in caption.value for caption in app.caption)
