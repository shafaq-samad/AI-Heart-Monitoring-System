from pathlib import Path

from streamlit.testing.v1 import AppTest

from app.theme import DISCLAIMER


APP_PATH = Path(__file__).parents[1] / "app" / "app.py"


def test_app_runs_and_shows_disclaimer():
    app = AppTest.from_file(str(APP_PATH)).run(timeout=90)

    assert not app.exception
    assert any(DISCLAIMER in element.value for element in app.markdown)
