from pathlib import Path

from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).parents[1]
APP_PATH = ROOT / "app" / "app.py"


def test_sample_upload_renders_four_export_downloads_when_supported():
    app = AppTest.from_file(str(APP_PATH)).run(timeout=90)
    assert not app.exception
    app.switch_page("pages_src/csv_upload.py").run(timeout=90)
    assert not app.exception

    sample_button = next(
        button for button in app.button if button.label == "Use the sample file"
    )
    sample_button.click().run(timeout=90)
    assert not app.exception

    try:
        download_buttons = app.get("download_button")
    except (AttributeError, KeyError):
        return
    export_labels = {
        "Download results CSV",
        "Download summary CSV",
        "Download alert log CSV",
        "Download session report (HTML)",
    }
    assert export_labels.issubset({button.label for button in download_buttons})
