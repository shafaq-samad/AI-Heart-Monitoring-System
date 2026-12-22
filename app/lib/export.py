"""Safe CSV and self-contained HTML exports for uploaded beat analyses."""

from datetime import datetime, timezone
import html

import numpy as np
import pandas as pd


CLASS_CODES = ("N", "S", "V", "F", "Q")
ALERT_LEVELS = ("info", "warning", "critical")
ALERT_CONFIG_FIELDS = (
    "vent_beats_threshold",
    "vent_window",
    "hr_threshold_bpm",
    "low_hr_threshold_bpm",
    "min_confidence",
)
def sanitize_cell(value):
    """Prefix spreadsheet formula starters in text cells to prevent execution."""
    if isinstance(value, (str, np.str_)) and str(value).startswith(
        ("=", "+", "-", "@", "\t", "\r")
    ):
        return "'" + str(value)
    return value


def sanitize_frame(df):
    """Sanitize text columns while leaving numeric columns, including negatives, intact."""
    if df is None:
        return pd.DataFrame()
    frame = df if isinstance(df, pd.DataFrame) else pd.DataFrame(df)
    sanitized = frame.copy()
    for column in sanitized.columns:
        dtype = sanitized[column].dtype
        if pd.api.types.is_object_dtype(dtype) or pd.api.types.is_string_dtype(dtype):
            sanitized[column] = sanitized[column].map(sanitize_cell)
    return sanitized


def _format_number(value, decimals=None):
    if isinstance(value, (float, np.floating)):
        if not np.isfinite(value):
            return ""
        if decimals is not None:
            return f"{float(value):.{decimals}f}"
        return np.format_float_positional(float(value), unique=True, trim="-")
    if isinstance(value, (int, np.integer)) and not isinstance(
        value, (bool, np.bool_)
    ):
        return str(int(value))
    return value


def _format_results(results_df):
    frame = sanitize_frame(results_df)
    if "beat_index" in frame.columns and "beat_number" not in frame.columns:
        frame = frame.rename(columns={"beat_index": "beat_number"})

    decimals = {
        "confidence": 3,
        "hr_bpm": 1,
        **{f"p_{class_name}": 4 for class_name in CLASS_CODES},
    }
    for column in frame.columns:
        if column in decimals:
            frame[column] = frame[column].map(
                lambda value: _format_number(value, decimals[column])
            )
        elif pd.api.types.is_float_dtype(frame[column].dtype):
            frame[column] = frame[column].map(_format_number)
    return frame


def results_csv(results_df, summary: dict) -> str:
    """Serialize only the per-beat table, with no metadata rows."""
    del summary
    frame = _format_results(results_df)
    return frame.to_csv(index=False)


def _summary_rows(summary: dict) -> list:
    rows = []

    def add(item, value):
        if value is not None:
            rows.append({"item": item, "value": value})

    add("File name", summary.get("file_name"))
    add("Generated timestamp (UTC)", summary.get("generated_at_utc"))
    for key, label in (
        ("rows_in", "Rows in"),
        ("rows_kept", "Rows kept"),
        ("rows_dropped", "Rows dropped"),
    ):
        add(label, summary.get(key))

    predicted_counts = summary.get("predicted_counts")
    if isinstance(predicted_counts, dict):
        for class_name in CLASS_CODES:
            add(f"Predicted count {class_name}", predicted_counts.get(class_name, 0))

    recorded_counts = summary.get("recorded_counts")
    if isinstance(recorded_counts, dict):
        for class_name in CLASS_CODES:
            add(f"Recorded count {class_name}", recorded_counts.get(class_name, 0))

    for note in summary.get("class_notes", []):
        add("Class comparison note", note)
    if summary.get("ratios_computed") is not None:
        add("RR ratios computed from file", summary["ratios_computed"])

    accuracy = summary.get("accuracy_vs_labels")
    if accuracy is not None:
        add("Accuracy vs labels (secondary)", accuracy)

    hr_stats = summary.get("hr_stats")
    if isinstance(hr_stats, dict):
        for key, label in (
            ("min", "Heart rate minimum (bpm)"),
            ("mean", "Heart rate mean (bpm)"),
            ("max", "Heart rate maximum (bpm)"),
        ):
            add(label, hr_stats.get(key))

    alert_counts = summary.get("alert_counts")
    if isinstance(alert_counts, dict):
        for level in ALERT_LEVELS:
            add(f"Alert count {level}", alert_counts.get(level, 0))

    config = summary.get("alert_config")
    if not isinstance(config, dict) and config is not None:
        config = {name: getattr(config, name, None) for name in ALERT_CONFIG_FIELDS}
    if isinstance(config, dict):
        for field in ALERT_CONFIG_FIELDS:
            add(f"AlertConfig {field}", config.get(field))
    return rows


def summary_csv(summary: dict) -> str:
    """Serialize available summary values as a two-column item/value CSV."""
    values = summary if isinstance(summary, dict) else {}
    frame = sanitize_frame(
        pd.DataFrame(_summary_rows(values), columns=["item", "value"])
    )
    if not frame.empty:
        formatted_values = []
        for item, value in zip(frame["item"], frame["value"]):
            if item.startswith("Heart rate ") and value is not None:
                value = _format_number(value, 1)
            elif item == "Accuracy vs labels (secondary)" and value is not None:
                value = _format_number(value, 3)
            else:
                value = _format_number(value)
            formatted_values.append(value)
        frame["value"] = formatted_values
    return frame.to_csv(index=False)


def _alert_rows(alerts, kept_rows=None) -> list[dict]:
    row_map = (
        None
        if kept_rows is None
        else np.asarray(kept_rows, dtype=np.int64).reshape(-1)
    )
    rows = []
    for alert in [] if alerts is None else alerts:
        if not isinstance(alert, dict):
            continue
        alert_index = _optional_int(alert.get("beat_index"))
        beat_number = None
        if alert_index is not None and alert_index >= 0:
            if row_map is None:
                beat_number = alert_index + 1
            elif alert_index < len(row_map):
                beat_number = int(row_map[alert_index]) + 1
        rows.append(
            {
                "beat_number": beat_number,
                "level": alert.get("level"),
                "rule": alert.get("rule"),
                "message": alert.get("message"),
            }
        )
    return rows


def alerts_csv(alerts, kept_rows=None) -> str:
    """Serialize alerts using 1-based original file data-row numbers.

    Alert beat_index values are zero-based positions among kept rows. When
    kept_rows is supplied, the original data row is kept_rows[beat_index] + 1.
    """
    columns = ["beat_number", "level", "rule", "message"]
    frame = pd.DataFrame(_alert_rows(alerts, kept_rows), columns=columns)
    return sanitize_frame(frame).to_csv(index=False)


def _optional_int(value):
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return None


def _optional_float(value):
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if np.isfinite(number) else None


def _get_value(source, key, default=None):
    if isinstance(source, dict):
        return source.get(key, default)
    return getattr(source, key, default)


def _class_counts(values):
    labels = np.asarray(values).reshape(-1)
    return {
        class_name: int(np.count_nonzero(labels == class_name))
        for class_name in CLASS_CODES
    }


def build_summary(
    validation,
    analysis,
    alert_config,
    file_name,
    ratios_computed: bool | None = None,
) -> dict:
    """Build export metadata from validation, analysis, and active alert settings."""
    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "labels_present": False,
    }
    if file_name is not None:
        summary["file_name"] = file_name

    rows_in = _optional_int(_get_value(validation, "n_rows_in"))
    rows_kept = _optional_int(_get_value(validation, "n_rows_kept"))
    if rows_in is not None:
        summary["rows_in"] = rows_in
    if rows_kept is not None:
        summary["rows_kept"] = rows_kept
    if rows_in is not None and rows_kept is not None:
        summary["rows_dropped"] = max(rows_in - rows_kept, 0)
    elif _get_value(validation, "dropped") is not None:
        dropped = _get_value(validation, "dropped")
        if hasattr(dropped, "__len__"):
            summary["rows_dropped"] = len(dropped)

    labels = _get_value(validation, "labels")
    if labels is not None:
        summary["labels_present"] = True
        summary["recorded_counts"] = _class_counts(labels)

    predicted_counts = _get_value(analysis, "class_counts")
    if isinstance(predicted_counts, dict):
        summary["predicted_counts"] = {
            class_name: _optional_int(predicted_counts.get(class_name)) or 0
            for class_name in CLASS_CODES
        }
    else:
        predicted_classes = _get_value(analysis, "predicted_class")
        if predicted_classes is not None:
            summary["predicted_counts"] = _class_counts(predicted_classes)

    if "recorded_counts" in summary and "predicted_counts" in summary:
        summary["class_notes"] = _class_comparison_notes(
            summary["predicted_counts"],
            summary["recorded_counts"],
        )

    accuracy = _optional_float(_get_value(analysis, "accuracy_vs_labels"))
    if accuracy is not None:
        summary["accuracy_vs_labels"] = accuracy

    hr_stats = _get_value(analysis, "hr_stats")
    if isinstance(hr_stats, dict):
        available_stats = {
            key: _optional_float(hr_stats.get(key))
            for key in ("min", "mean", "max")
        }
        summary["hr_stats"] = {
            key: value for key, value in available_stats.items() if value is not None
        }

    alert_counts = _get_value(analysis, "alert_summary")
    if isinstance(alert_counts, dict):
        summary["alert_counts"] = {
            level: _optional_int(alert_counts.get(level)) or 0
            for level in ALERT_LEVELS
        }

    config_values = {}
    for field in ALERT_CONFIG_FIELDS:
        value = _get_value(alert_config, field)
        if value is not None:
            config_values[field] = value
    if config_values:
        summary["alert_config"] = config_values

    record = _get_value(validation, "record")
    if record is not None:
        summary["record"] = record

    if ratios_computed is not None:
        summary["ratios_computed"] = bool(ratios_computed)
    return summary


def _class_comparison_notes(predicted_counts, recorded_counts) -> list[str]:
    notes = []
    for class_name in CLASS_CODES:
        predicted = _optional_int(predicted_counts.get(class_name)) or 0
        recorded = _optional_int(recorded_counts.get(class_name)) or 0
        if predicted > 0 and recorded == 0:
            notes.append(
                f"Class {class_name} was predicted for {predicted} beats but none "
                f"were recorded as {class_name} in the file"
            )
        elif recorded > 0 and predicted == 0:
            notes.append(
                f"Class {class_name} was recorded for {recorded} beats but was "
                "never predicted"
            )
    return notes


def _escape(value) -> str:
    if value is None:
        return ""
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return ""
    escaped = html.escape(str(_format_number(value)), quote=True)
    return escaped.replace("http://", "http&#58;//").replace(
        "https://", "https&#58;//"
    )


def _table(headers, rows) -> str:
    header_html = "".join(f"<th>{_escape(header)}</th>" for header in headers)
    body_html = "".join(
        "<tr>" + "".join(f"<td>{_escape(value)}</td>" for value in row) + "</tr>"
        for row in rows
    )
    return (
        f"<div class='table-wrap'><table><thead><tr>{header_html}</tr></thead>"
        f"<tbody>{body_html}</tbody></table></div>"
    )


def _metrics_sensitivity(metrics_note, class_name):
    if not isinstance(metrics_note, dict):
        return None
    sensitivity = metrics_note.get("sensitivity")
    if isinstance(sensitivity, dict):
        value = sensitivity.get(class_name)
        if isinstance(value, dict):
            value = value.get("sensitivity")
        return _optional_float(value)
    per_class = metrics_note.get("per_class")
    if isinstance(per_class, dict):
        values = per_class.get(class_name)
        if isinstance(values, dict):
            return _optional_float(values.get("sensitivity"))
    return _optional_float(metrics_note.get(f"{class_name}_sensitivity"))


def report_html(
    summary: dict,
    results_df,
    alerts,
    model_info,
    metrics_note,
    kept_rows=None,
) -> str:
    """Render a self-contained, escaped HTML session report for printing.

    ``model_info`` may contain ``variant`` and ``seed``. ``metrics_note`` may
    contain ``sensitivity`` keyed by AAMI class, or a ``per_class`` mapping.
    """
    summary = summary if isinstance(summary, dict) else {}
    model_info = model_info if isinstance(model_info, dict) else {}
    if isinstance(results_df, pd.DataFrame):
        results = results_df
    elif results_df is None:
        results = pd.DataFrame()
    else:
        results = pd.DataFrame(results_df)
    alert_rows = [
        alert
        for alert in ([] if alerts is None else alerts)
        if isinstance(alert, dict)
    ]
    alert_rows = _alert_rows(alert_rows, kept_rows)

    validation_rows = []
    for key, label in (
        ("file_name", "File name"),
        ("record", "Record"),
        ("rows_in", "Rows in"),
        ("rows_kept", "Rows kept"),
        ("rows_dropped", "Rows dropped"),
    ):
        if summary.get(key) is not None:
            validation_rows.append((label, summary[key]))

    counts_rows = []
    predicted_counts = summary.get("predicted_counts")
    if isinstance(predicted_counts, dict):
        for class_name in CLASS_CODES:
            counts_rows.append(
                (class_name, predicted_counts.get(class_name, 0))
            )

    recorded_counts = summary.get("recorded_counts")
    recorded_section = ""
    if isinstance(recorded_counts, dict):
        prediction_counts = (
            predicted_counts if isinstance(predicted_counts, dict) else {}
        )
        recorded_rows = [
            (
                class_name,
                recorded_counts.get(class_name, 0),
                prediction_counts.get(class_name, 0),
            )
            for class_name in CLASS_CODES
        ]
        recorded_section = (
            "<section><h2>Recorded and predicted classes</h2>"
            "<p>Recorded labels come from the uploaded file. Accuracy is secondary.</p>"
            + _table(["Class", "Recorded", "Predicted"], recorded_rows)
        )
        accuracy = summary.get("accuracy_vs_labels")
        if accuracy is not None:
            recorded_section += (
                "<p>Accuracy versus recorded labels (secondary): "
                f"{_escape(_format_number(accuracy, 3))}.</p>"
            )
        recorded_section += "</section>"

    class_notes = summary.get("class_notes", [])
    class_notes_section = ""
    if class_notes:
        class_notes_section = (
            "<section><h2>Class-count observations</h2><ul>"
            + "".join(f"<li>{_escape(note)}</li>" for note in class_notes)
            + "</ul></section>"
        )

    heart_rate_rows = []
    hr_stats = summary.get("hr_stats")
    if isinstance(hr_stats, dict):
        for key, label in (
            ("min", "Minimum"),
            ("mean", "Mean"),
            ("max", "Maximum"),
        ):
            if hr_stats.get(key) is not None:
                value = _optional_float(hr_stats[key])
                if value is not None:
                    heart_rate_rows.append((label, f"{value:.1f} bpm"))

    alert_config = summary.get("alert_config")
    config_rows = []
    if isinstance(alert_config, dict):
        config_rows = [
            (field, alert_config[field])
            for field in ALERT_CONFIG_FIELDS
            if field in alert_config
        ]

    alert_table = _table(
        ["beat_number", "Level", "Rule", "Message"],
        [
            (
                alert.get("beat_number"),
                alert.get("level"),
                alert.get("rule"),
                alert.get("message"),
            )
            for alert in alert_rows
        ],
    )
    results = _format_results(results)
    results_table = _table(
        list(results.columns),
        results.itertuples(index=False, name=None),
    )
    s_sensitivity = _metrics_sensitivity(metrics_note, "S")
    f_sensitivity = _metrics_sensitivity(metrics_note, "F")
    if s_sensitivity is not None and f_sensitivity is not None:
        rare_class_note = (
            "The model can be weak on rare classes. Chosen-model test sensitivity "
            f"is S: {_escape(f'{s_sensitivity:.1%}')}, "
            f"F: {_escape(f'{f_sensitivity:.1%}')}, from the saved evaluation metrics."
        )
    else:
        rare_class_note = (
            "The model can be weak on rare classes. Chosen-model test sensitivities "
            "for S and F were unavailable in the saved metrics."
        )

    generated_at = summary.get("generated_at_utc")
    if generated_at is None:
        generated_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    variant = model_info.get("variant")
    seed = model_info.get("seed")
    model_label = "Not available"
    if variant is not None:
        model_label = str(variant)
        if seed is not None:
            model_label += f", seed {seed}"

    class_section = (
        "<section><h2>Predicted class counts</h2>"
        f"{_table(['Class', 'Predicted beats'], counts_rows)}</section>"
        if counts_rows
        else ""
    )
    hr_section = (
        "<section><h2>Heart-rate statistics</h2>"
        f"{_table(['Statistic', 'Value'], heart_rate_rows)}</section>"
        if heart_rate_rows
        else ""
    )
    config_section = (
        "<section><h2>Alert thresholds used</h2>"
        "<p>Illustrative, non-clinical settings.</p>"
        f"{_table(['Setting', 'Value'], config_rows)}</section>"
        if config_rows
        else ""
    )
    results_section = (
        "<section><h2>Per-beat results</h2>"
        f"{results_table}</section>"
        if len(results.columns)
        else ""
    )
    alert_section = (
        "<section><h2>Alert log</h2>"
        f"{alert_table}</section>"
        if alert_rows
        else "<section><h2>Alert log</h2><p>No alerts were recorded.</p></section>"
    )
    ratio_caveat = (
        "<li>If RR ratios were computed from file row order, the first 9 rows can "
        "have different ratios because preceding beat history is unavailable.</li>"
        if summary.get("ratios_computed") is True
        else ""
    )

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ECG Session Report</title>
<style>
    :root {{ color-scheme: light; font-family: Arial, sans-serif; color: #20233A; }}
    body {{ margin: 0 auto; max-width: 1050px; padding: 2rem; line-height: 1.5; }}
    h1, h2 {{ color: #000055; }}
    .disclaimer {{ border: 2px solid #A12622; padding: 1rem; font-weight: 700; }}
    .table-wrap {{ overflow-x: auto; }}
    table {{ border-collapse: collapse; width: 100%; margin: 0.75rem 0 1.5rem; }}
    th, td {{ border: 1px solid #B9BDDD; padding: 0.45rem 0.6rem; text-align: left; }}
    th {{ background: #F2F3F8; }}
    .meta {{ color: #5F6B7A; }}
    @media print {{
        body {{ max-width: none; padding: 0; font-size: 10pt; }}
        section {{ break-inside: avoid; }}
        table {{ font-size: 9pt; }}
        .table-wrap {{ overflow: visible; }}
        .disclaimer {{ border-color: #000; }}
    }}
</style>
</head>
<body>
<h1>ECG Session Report</h1>
<div class="disclaimer">Student project. Not a medical device. Not for diagnosis or clinical use.</div>
<section><h2>File and validation summary</h2>
{_table(['Item', 'Value'], validation_rows)}
<p>Beat numbering is 1-based and refers to the original file data row, excluding the header, not the position among kept rows. Alerts use a zero-based position among kept rows and map to the original data row with int(kept_rows[beat_index]) + 1.</p>
<p>Model variant and seed: {_escape(model_label)}.</p></section>
{class_section}
{recorded_section}
{class_notes_section}
{hr_section}
{config_section}
{alert_section}
<section><h2>Limitations</h2>
<ul>
<li>Uploaded beats are not band-pass filtered.</li>
{ratio_caveat}
<li>{rare_class_note}</li>
<li>Heart rate is based on a single RR interval, so alerts can repeat when a condition clears and becomes active again.</li>
<li>A short sample says little about model quality.</li>
</ul></section>
{results_section}
<p class="meta">Generated at {_escape(generated_at)} (UTC).</p>
</body>
</html>"""
