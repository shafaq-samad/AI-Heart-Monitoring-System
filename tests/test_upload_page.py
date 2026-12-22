from pathlib import Path

from streamlit.testing.v1 import AppTest

from app.theme import DISCLAIMER


ROOT = Path(__file__).parents[1]
APP_PATH = ROOT / "app" / "app.py"
SAMPLE_PATH = ROOT / "app" / "static" / "sample" / "sample_beats.csv"


def test_upload_page_sample_and_file_uploader_paths():
    app = AppTest.from_file(str(APP_PATH)).run(timeout=90)
    assert not app.exception
    app.switch_page("pages_src/csv_upload.py").run(timeout=90)

    assert not app.exception
    assert any("s0" in element.value for element in app.markdown)
    assert any(DISCLAIMER in element.value for element in app.markdown)

    sample_button = next(
        button for button in app.button if button.label == "Use the sample file"
    )
    sample_button.click().run(timeout=90)
    assert not app.exception
    assert any(metric.label == "Predicted class" for metric in app.metric)
    assert len(app.dataframe) > 0

    app.file_uploader[0].set_value(
        ("sample_beats.csv", SAMPLE_PATH.read_bytes(), "text/csv")
    ).run(timeout=90)
    assert not app.exception
    assert any(metric.label == "Predicted class" for metric in app.metric)
    assert len(app.dataframe) > 0
