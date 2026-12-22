from pathlib import Path

import numpy as np

from app.lib.analysis import analyse_upload
from app.lib.csv_io import CLASSES, ValidationResult, validate_csv


SAMPLE_PATH = (
    Path(__file__).parents[1]
    / "app"
    / "static"
    / "sample"
    / "sample_beats.csv"
)


def test_invalid_validation_returns_without_loading_model():
    validation = ValidationResult(ok=False, errors=["CSV has no valid rows."])

    assert analyse_upload(validation) is None


def test_analysis_of_real_sample_csv():
    # Slow because it loads the real model.
    validation = validate_csv(SAMPLE_PATH.read_bytes())
    assert validation.ok

    result = analyse_upload(validation)

    assert result is not None
    probabilities = result["probabilities"]
    assert probabilities.shape == (30, 5)
    assert np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-6)
    assert result["results_df"].columns.tolist() == [
        "beat_number",
        "predicted_class",
        "confidence",
        "p_N",
        "p_S",
        "p_V",
        "p_F",
        "p_Q",
        "hr_bpm",
        "recorded_label",
        "match",
    ]
    assert set(result["class_counts"]) == set(CLASSES)
    assert sum(result["class_counts"].values()) == 30
    assert all(np.isfinite(value) for value in result["hr_stats"].values())
    assert isinstance(result["alerts"], list)
    assert result["confusion"].shape == (5, 5)
    assert result["confusion"].sum() == 30
    assert result["accuracy_vs_labels"] is not None
    assert np.array_equal(
        result["results_df"]["recorded_label"].to_numpy(),
        validation.labels,
    )
