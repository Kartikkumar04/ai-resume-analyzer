"""Streamlit AppTest smoke tests for app.py."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def test_app_renders_initial_upload_prompt():
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=30)
    assert not at.exception
    assert len(at.info) >= 1


def test_app_runs_sample_resume_analysis():
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=30)
    assert not at.exception

    # Switch input mode radio in sidebar to "Try Sample Resume"
    at.sidebar.radio[0].set_value("Try Sample Resume")
    at.run(timeout=30)
    assert not at.exception
    assert len(at.metric) >= 5
