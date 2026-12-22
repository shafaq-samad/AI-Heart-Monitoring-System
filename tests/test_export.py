from io import StringIO
import re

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
        "ratios_computed": True,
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
            "beat_number": [1, 2],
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
    assert round_trip["beat_number"].tolist() == [1, 2]


def test_formula_starters_are_sanitized_only_in_text_csv_cells():
    results = pd.DataFrame(
        {
            "beat_number": [1],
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
    assert alerts_csv([]).strip() == "beat_number,level,rule,message"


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
            "beat_number": [1],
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

    assert alerts_csv([]).startswith("beat_number,level,rule,message")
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


def test_alerts_and_report_map_kept_positions_to_original_data_rows():
    alerts = [
        {"beat_index": 0, "level": "warning", "rule": "first", "message": "one"},
        {"beat_index": 2, "level": "critical", "rule": "third", "message": "four"},
    ]
    kept_rows = np.asarray([0, 2, 3])

    text = alerts_csv(alerts, kept_rows)
    frame = pd.read_csv(StringIO(text))

    assert frame.columns.tolist() == ["beat_number", "level", "rule", "message"]
    assert frame["beat_number"].tolist() == [1, 4]
    report = report_html({}, None, alerts, {}, None, kept_rows=kept_rows)
    assert "<td>1</td><td>warning</td>" in report
    assert "<td>4</td><td>critical</td>" in report
    assert "Beat numbering is 1-based" in report
    assert "int(kept_rows[beat_index]) + 1" in report


def test_export_rounding_and_numeric_values_use_no_scientific_notation():
    results = pd.DataFrame(
        {
            "beat_number": [1],
            "confidence": [0.987654],
            "p_N": [0.987654],
            "p_S": [0.0000001],
            "p_V": [0.00003456],
            "p_F": [0.012345],
            "p_Q": [0.0000001],
            "hr_bpm": [72.26],
        }
    )
    result_text = results_csv(results, {})

    assert "0.988,0.9877,0.0000,0.0000,0.0123,0.0000,72.3" in result_text
    assert re.search(r"\d(?:\.\d+)?e[-+]\d+", result_text, re.IGNORECASE) is None

    summary = {
        "accuracy_vs_labels": 0.987654,
        "recorded_counts": {"N": 1, "S": 0, "V": 0, "F": 0, "Q": 0},
        "hr_stats": {"min": 60.06, "mean": 75.04, "max": 90.05},
    }
    summary_text = summary_csv(summary)
    assert "Accuracy vs labels (secondary),0.988" in summary_text
    assert "Heart rate minimum (bpm),60.1" in summary_text
    assert "Heart rate mean (bpm),75.0" in summary_text
    assert "Heart rate maximum (bpm),90.0" in summary_text
    assert re.search(r"\d(?:\.\d+)?e[-+]\d+", summary_text, re.IGNORECASE) is None

    report = report_html(summary, results, [], {}, None)
    assert "60.1 bpm" in report
    assert "0.988" in report
    assert "0.9877" in report
    assert "72.3" in report
    assert re.search(r"\d(?:\.\d+)?e[-+]\d+", report, re.IGNORECASE) is None


def test_ratio_caveat_only_appears_when_ratios_were_computed():
    computed = build_summary(None, None, None, "file.csv", ratios_computed=True)
    supplied = build_summary(None, None, None, "file.csv", ratios_computed=False)

    assert "first 9 rows" in report_html(computed, None, [], {}, None)
    supplied_report = report_html(supplied, None, [], {}, None)
    assert "first 9 rows" not in supplied_report
    assert "RR ratios computed from file,False" in summary_csv(supplied)


def test_class_comparison_notes_come_from_recorded_and_predicted_counts():
    class Validation:
        labels = np.asarray(["N", "S", "S"])

    analysis = {
        "class_counts": {"N": 1, "S": 0, "V": 2, "F": 5, "Q": 0},
    }
    summary = build_summary(Validation(), analysis, None, "file.csv")

    assert summary["class_notes"] == [
        "Class S was recorded for 2 beats but was never predicted",
        "Class V was predicted for 2 beats but none were recorded as V in the file",
        "Class F was predicted for 5 beats but none were recorded as F in the file",
    ]
    summary_text = summary_csv(summary)
    report = report_html(summary, None, [], {}, None)
    for note in summary["class_notes"]:
        assert note in summary_text
        assert note in report
