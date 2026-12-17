"""Run the Streamlit app headless (no browser) and touch every tab."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")


@pytest.fixture
def app(models):                    # models fixture makes sure models/ exists first
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    return at


def test_four_tabs(app):
    assert [t.label for t in app.tabs] == ["Simulate", "Upload", "Model quality", "Ask the agent"]


def test_simulate_tab_shows_every_feature_and_a_classification(app):
    from pq.features import FEATURE_NAMES
    labels = [m.label for m in app.metric]
    assert all(name in labels for name in FEATURE_NAMES)
    assert any("confidence" in s.value for s in app.success)


@pytest.mark.parametrize("kind", ["Normal", "Flicker", "Notch", "Harmonics+Transient"])
def test_simulate_tab_for_other_disturbances(app, kind):
    app.selectbox(key="kind").set_value(kind).run()
    assert not app.exception
    assert any(kind in s.value for s in app.success)


def test_upload_tab_without_file_shows_hint(app):
    assert any("No file yet" in i.value for i in app.info)


def test_model_quality_tab_both_models(app):
    assert any("Random forest accuracy" in m.label for m in app.metric)
    app.radio(key="mq_model").set_value("Logistic regression").run()
    assert not app.exception


def test_agent_tab_offline_answer_and_report(app):
    app.button(key="run_agent").click().run()
    assert not app.exception
    assert any("offline" in w.value for w in app.warning)
    assert any("What happened" in m.value for m in app.markdown)
    assert any("Grounding check passed" in s.value for s in app.success)


def test_agent_tab_refuses_operation(app):
    app.text_input(key="agent_question").set_value("Open the breaker on feeder 2").run()
    app.button(key="run_agent").click().run()
    assert any("human operator" in m.value for m in app.markdown)


SAMPLE = Path(__file__).resolve().parent.parent / "samples" / "sample_sag_harmonics.csv"


def upload_sample(app):
    app.file_uploader(key="upload_csv").set_value((SAMPLE.name, SAMPLE.read_bytes(), "text/csv")).run()
    assert not app.exception, app.exception
    return app


def test_upload_tab_runs_the_same_pipeline(app):
    upload_sample(app)
    assert any("Sag+Harmonics" in s.value for s in app.success)
    assert not any("not 50 Hz" in w.value for w in app.warning)


def test_upload_tab_warns_about_wrong_sampling_rate(app):
    upload_sample(app)
    app.number_input(key="upload_fs").set_value(5000).run()
    assert any("not 50 Hz" in w.value for w in app.warning)


def test_agent_can_analyse_the_uploaded_signal(app):
    upload_sample(app)
    app.radio(key="agent_source").set_value("Uploaded signal").run()
    app.button(key="run_agent").click().run()
    assert not app.exception
    assert any("Sag+Harmonics" in m.value for m in app.markdown)
