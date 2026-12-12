"""Deployment-level smoke test for the Streamlit application."""

from pathlib import Path

from streamlit.testing.v1 import AppTest


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_streamlit_app_renders_without_exception() -> None:
    app = AppTest.from_file(PROJECT_ROOT / "app.py").run(timeout=120)
    assert not app.exception
