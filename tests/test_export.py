from io import StringIO

import numpy as np
import pandas as pd

from app.lib.export import (
    alerts_csv,
    build_summary,
    report_html,
    results_csv,
    sanitize_cell,
    sanitize_frame,
    summary_csv,
)


def _full_summary():
    return {
        "file_name": "sample_beats.csv",
        "record": "233",
        "generated_at_utc": "2026-12-20T00:00:00Z",
        "rows_in": 4,
        "rows_kept": 3,
        "rows_dropped": 1,
        "labels_present": True,
        "predicted_counts": {"N": 2, "S": 0, "V": 1, "F": 0, "Q": 0},
        "recorded_counts": {"N": 1, "S": 0, "V": 2, "F": 0, "Q": 0},
        "accuracy_vs_labels": 2 / 3,
        "hr_stats": {"min": 60.0, "mean": 75.0, "max": 90.0},
        "alert_counts": {"info": 0, "warning": 1, "critical": 2},
        "alert_config": {
            "vent_beats_threshold": 3,
            "vent_window": 10,
            "hr_threshold_bpm": 120.0,
            "low_hr_threshold_bpm": 40.0,
            "min_confidence": 0.25,
        },
    }


def test_results_csv_contains_only_the_table_and_round_trips():
    results = pd.DataFrame(
        {
            "beat_index": [1, 2],
            "predicted_class": ["N", "V"],
            "confidence": [0.9, 0.8],
            "p_N": [0.9, 0.1],
            "p_V": [0.1, 0.8],
        }
    )

    text = results_csv(results, {"rows_in": 2})
    round_trip = pd.read_csv(StringIO(text))

    assert round_trip.columns.tolist() == results.columns.tolist()
    assert len(round_trip) == 2
    assert round_trip["beat_index"].tolist() == [1, 2]


def test_formula_starters_are_sanitized_only_in_text_csv_cells():
    results = pd.DataFrame(
        {
            "beat_index": [1],
            "record": ["=HYPERLINK(\"https://example.invalid\")"],
            "label": ["+cmd"],
            "hr_bpm": [-5.0],
        }
    )
    results_text = results_csv(results, {})
    assert "'=HYPERLINK" in results_text
    assert "'+cmd" in results_text
    assert "-5.0" in results_text
    assert sanitize_cell(-5.0) == -5.0
    sanitized = sanitize_frame(pd.DataFrame({"number": [-5.0]}))
    assert sanitized.loc[0, "number"] == -5.0

    summary = _full_summary()
    summary["file_name"] = "=HYPERLINK(\"https://example.invalid\")"
    summary["hr_stats"]["min"] = -5.0
    summary_text = summary_csv(summary)
    assert "'=HYPERLINK" in summary_text
    summary_frame = pd.read_csv(StringIO(summary_text))
    min_hr = summary_frame.loc[
        summary_frame["item"] == "Heart rate minimum (bpm)", "value"
    ].iloc[0]
    assert float(min_hr) == -5.0

    alert_text = alerts_csv(
        [{"beat_index": 0, "level": "warning", "rule": "+cmd", "message": "=1+1"}]
    )
    assert "'+cmd" in alert_text
    assert "'=1+1" in alert_text
    assert alerts_csv([]).strip() == "beat_index,level,rule,message"


def test_summary_csv_has_all_class_counts_and_alert_config_fields():
    text = summary_csv(_full_summary())
    frame = pd.read_csv(StringIO(text))

    for class_name in ("N", "S", "V", "F", "Q"):
        assert f"Predicted count {class_name}" in frame["item"].tolist()
        assert f"Recorded count {class_name}" in frame["item"].tolist()
    for field in (
        "vent_beats_threshold",
        "vent_window",
        "hr_threshold_bpm",
        "low_hr_threshold_bpm",
        "min_confidence",
    ):
        assert f"AlertConfig {field}" in frame["item"].tolist()
    assert "Accuracy vs labels (secondary)" in frame["item"].tolist()
    assert frame.columns.tolist() == ["item", "value"]


def test_report_escapes_user_values_and_contains_required_sections():
    summary = _full_summary()
    summary["file_name"] = "<script>alert(1)</script>.csv"
    summary["record"] = "<script>record</script>"
    results = pd.DataFrame(
        {
            "beat_index": [1],
            "predicted_class": ["N"],
            "recorded_label": ["<script>label</script>"],
        }
    )
    alerts = [
        {
            "beat_index": 0,
            "level": "warning",
            "rule": "test",
            "message": "<script>alert(1)</script>",
        }
    ]
    report = report_html(
        summary,
        results,
        alerts,
        {"variant": "smote", "seed": 42},
        {"sensitivity": {"S": 0.135, "F": 0.036}},
    )

    assert "<script" not in report
    assert "&lt;script&gt;" in report
    assert "http://" not in report
    assert "https://" not in report
    assert "<link" not in report
    assert "<img" not in report
    assert "Student project. Not a medical device. Not for diagnosis or clinical use." in report
    assert "Uploaded beats are not band-pass filtered." in report
    assert "first 9 rows" in report
    assert "Heart rate is based on a single RR interval" in report
    assert "A short sample says little about model quality." in report
    assert "Alert thresholds used" in report
    assert "vent_beats_threshold" in report
    assert "<td>F</td><td>0</td><td>0</td>" in report
    assert "S: 13.5%" in report
    assert "F: 3.6%" in report


def test_partial_summary_and_empty_alerts_render_without_labels_or_metrics():
    summary = build_summary(None, None, None, None)

    assert alerts_csv([]).startswith("beat_index,level,rule,message")
    assert summary_csv(summary).startswith("item,value")
    report = report_html({}, None, [], {}, None)

    assert "No alerts were recorded." in report
    assert "Recorded and predicted classes" not in report
    assert "Chosen-model test sensitivities for S and F were unavailable" in report
    assert "Student project. Not a medical device." in report


def test_build_summary_counts_labels_and_rows_from_validation():
    class Validation:
        n_rows_in = 4
        n_rows_kept = 3
        labels = np.asarray(["N", "V", "V"])
        record = "233"

    analysis = {
        "class_counts": {"N": 2, "S": 0, "V": 1, "F": 0, "Q": 0},
        "accuracy_vs_labels": 2 / 3,
        "hr_stats": {"min": 60, "mean": 75, "max": 90},
        "alert_summary": {"info": 0, "warning": 1, "critical": 0},
    }
    config = {
        "vent_beats_threshold": 3,
        "vent_window": 10,
        "hr_threshold_bpm": 120,
        "low_hr_threshold_bpm": 40,
        "min_confidence": 0.0,
    }

    summary = build_summary(Validation(), analysis, config, "sample.csv")

    assert summary["rows_dropped"] == 1
    assert summary["predicted_counts"] == analysis["class_counts"]
    assert summary["recorded_counts"] == {"N": 1, "S": 0, "V": 2, "F": 0, "Q": 0}
    assert summary["record"] == "233"
    assert summary["alert_config"] == config
