import json

import numpy as np
import pytest

from app.lib.evaluation import (
    confusion_array,
    load_classical_results,
    load_metrics,
    load_per_patient,
    load_robustness,
    low_support_classes,
    normalise_rows,
    per_class_table,
    robustness_curve,
    runs_dataframe,
    summarise_by_variant,
)
from src.config import MODELS_DIR
from src.labels import CLASSES


def _metric_entry():
    return {
        "variant": "plain",
        "seed": 1,
        "val_f1": 0.5,
        "test": {
            "macro_f1": (0.8888888889 + 0.6666666667 + 0.5) / 5,
            "macro_f1_nsvf": (0.8888888889 + 0.6666666667 + 0.5) / 4,
            "accuracy": 0.6,
            "per_class": {
                "N": {"sensitivity": 1.0, "precision": 0.8, "f1": 0.8888888889, "beats": 4},
                "S": {"sensitivity": 0.5, "precision": 1.0, "f1": 0.6666666667, "beats": 2},
                "V": {"sensitivity": 0.5, "precision": 0.5, "f1": 0.5, "beats": 2},
                "F": {"sensitivity": 0.0, "precision": 0.0, "f1": 0.0, "beats": 1},
                "Q": {"sensitivity": 0.0, "precision": 0.0, "f1": 0.0, "beats": 1},
            },
            "confusion": [
                [4, 0, 0, 0, 0],
                [1, 1, 0, 0, 0],
                [0, 0, 1, 1, 0],
                [0, 0, 1, 0, 0],
                [0, 0, 0, 1, 0],
            ],
        },
    }


def test_runs_dataframe_and_variant_summary():
    metrics = {"runs": [_metric_entry(), {**_metric_entry(), "seed": 2}]}
    runs = runs_dataframe(metrics)
    summary = summarise_by_variant(runs).set_index("variant")

    assert len(runs) == 2
    assert runs.loc[0, "S_sensitivity"] == 0.5
    assert runs.loc[0, "F_precision"] == 0.0
    assert summary.loc["plain", "macro_f1_mean"] == pytest.approx((0.8888888889 + 0.6666666667 + 0.5) / 5)
    assert summary.loc["plain", "macro_f1_std"] == 0.0


def test_per_class_confusion_and_low_support_helpers():
    entry = _metric_entry()
    table = per_class_table(entry)
    cm = confusion_array(entry)

    assert list(table.index) == CLASSES
    assert cm.shape == (5, 5)
    assert low_support_classes(entry, min_beats=2) == ["F", "Q"]


def test_normalise_rows_leaves_zero_rows_as_zero():
    normalized = normalise_rows(np.array([[2, 2, 0, 0, 0], [0, 0, 0, 0, 0]]))

    np.testing.assert_allclose(normalized[0], [0.5, 0.5, 0, 0, 0])
    np.testing.assert_array_equal(normalized[1], np.zeros(5))


def test_load_metrics_missing_file_has_training_command(tmp_path):
    with pytest.raises(FileNotFoundError, match=r"python.exe -m src.train"):
        load_metrics(tmp_path / "missing.json")


def test_classical_results_missing_returns_none_and_schema_is_checked(tmp_path):
    assert load_classical_results(tmp_path / "missing.json") is None
    invalid = tmp_path / "classical.json"
    invalid.write_text(json.dumps([{"name": "baseline"}]), encoding="utf-8")
    with pytest.raises(ValueError, match="missing"):
        load_classical_results(invalid)


@pytest.mark.skipif(
    not (MODELS_DIR / "cnn_metrics.json").is_file(),
    reason="run .venv\\Scripts\\python.exe -m src.train to create CNN metrics",
)
def test_real_saved_metrics_recompute_from_confusion_matrices():
    metrics = load_metrics(MODELS_DIR / "cnn_metrics.json")
    runs = metrics["runs"]

    for run in runs:
        test_metrics = run["test"]
        table = per_class_table(run)
        cm = confusion_array(run)

        assert cm.shape == (5, 5)
        np.testing.assert_array_equal(
            cm.sum(axis=1),
            table["beats"].to_numpy(dtype=np.int64),
        )
        true_positive = np.diag(cm).astype(float)
        expected_sensitivity = np.divide(
            true_positive,
            cm.sum(axis=1),
            out=np.zeros(5),
            where=cm.sum(axis=1) != 0,
        )
        expected_precision = np.divide(
            true_positive,
            cm.sum(axis=0),
            out=np.zeros(5),
            where=cm.sum(axis=0) != 0,
        )
        np.testing.assert_allclose(
            expected_sensitivity,
            table["sensitivity"].to_numpy(dtype=float),
            atol=1e-6,
        )
        np.testing.assert_allclose(
            expected_precision,
            table["precision"].to_numpy(dtype=float),
            atol=1e-6,
        )
        expected_f1 = np.divide(
            2 * expected_sensitivity * expected_precision,
            expected_sensitivity + expected_precision,
            out=np.zeros(5),
            where=(expected_sensitivity + expected_precision) != 0,
        )
        np.testing.assert_allclose(
            expected_f1.mean(),
            test_metrics["macro_f1"],
            atol=1e-6,
        )
        np.testing.assert_allclose(
            expected_f1[:4].mean(),
            test_metrics["macro_f1_nsvf"],
            atol=1e-6,
        )
        assert "Q" in low_support_classes(run)


def test_patient_and_robustness_files_are_optional_and_flattened(tmp_path):
    assert load_per_patient(tmp_path / "missing.json") is None
    assert load_robustness(tmp_path / "missing.json") is None

    sensitivity = {"N": 1.0, "S": None, "V": 0.5, "F": None, "Q": None}
    patients = tmp_path / "patients.json"
    patients.write_text(json.dumps({"CNN": [{
        "record": 100, "beats": 4, "macro_f1_present": 0.8, "accuracy": 0.75,
        "counts": {"N": 2, "S": 0, "V": 2, "F": 0, "Q": 0}, "sensitivity": sensitivity,
    }]}))
    table = load_per_patient(patients)["CNN"]
    assert table.loc[0, "V_sensitivity"] == 0.5
    assert np.isnan(table.loc[0, "S_sensitivity"])

    damage = tmp_path / "damage.json"
    row = {"test": "noise", "level": 6, "fill": None, "model": "CNN", "sensitivity": sensitivity}
    damage.write_text(json.dumps([{**row, "seed": 1, "macro_f1": 0.2}, {**row, "seed": 2, "macro_f1": 0.4}]))
    curve = robustness_curve(load_robustness(damage), "noise")
    assert curve.loc[0, "mean"] == pytest.approx(0.3)
    with pytest.raises(ValueError):
        robustness_curve(load_robustness(damage), "gap", fill="flat")
