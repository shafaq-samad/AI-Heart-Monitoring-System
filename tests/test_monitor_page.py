from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src.config import PROCESSED_DIR
from src.split import TEST

APP_PATH = Path(__file__).parents[1] / "app" / "app.py"
DISCLAIMER = "Student project. Not a medical device. Not for diagnosis or clinical use."


@pytest.mark.skipif(
    not (PROCESSED_DIR / "beats.npz").is_file(), reason="run src.preprocess first"
)
def test_patient_monitor_uses_test_records_and_shows_disclaimer():
    # Slow because it loads the real model.
    app = AppTest.from_file(str(APP_PATH)).run(timeout=90)

    assert not app.exception
    selector = next(widget for widget in app.selectbox if widget.label == "Test record")
    assert set(selector.options) == {f"Record {record}" for record in TEST}
    assert any(DISCLAIMER in element.value for element in app.markdown)
