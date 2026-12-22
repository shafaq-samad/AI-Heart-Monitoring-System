import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).parents[1]
APP_DIR = ROOT / "app"
APP_PATH = APP_DIR / "app.py"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from theme import DISCLAIMER


def _load_page(page_name):
    app = AppTest.from_file(str(APP_PATH)).run(timeout=90)
    assert not app.exception
    app.switch_page(f"pages_src/{page_name}.py").run(timeout=90)
    assert not app.exception
    assert any(DISCLAIMER in element.value for element in app.markdown)
    return app


def _assert_headings(app, expected):
    actual = {element.value for element in app.subheader}
    assert set(expected).issubset(actual)


@pytest.mark.skipif(
    not (ROOT / "data" / "processed" / "beats.npz").is_file(),
    reason="run src.preprocess first",
)
def test_data_exploration_page_loads_with_main_sections():
    app = _load_page("data_exploration")

    _assert_headings(
        app,
        {
            "Dataset summary",
            "Beat counts per class and split",
            "Class imbalance",
            "Example heartbeats",
            "Differences between patients",
            "Noise and filtering",
            "Synthetic data",
        },
    )


def test_evaluation_page_loads_with_headline_comparison():
    app = _load_page("evaluation_comparison")

    _assert_headings(
        app,
        {
            "How to read this page",
            "Headline comparison",
            "Chosen model",
            "Per-class sensitivity and precision",
            "Confusion matrix",
            "Results across seeds",
            "Rare-class failures",
            "Differences between patients",
            "Noise and lost signal",
            "Classification time per beat",
            "Verify against saved metrics",
        },
    )
    assert app.dataframe
    headline_table = app.dataframe[0].value
    assert "Model" in headline_table.columns
    if not (ROOT / "models" / "classical_metrics.json").is_file():
        assert "Waiting for classical model results" in headline_table["Model"].tolist()
