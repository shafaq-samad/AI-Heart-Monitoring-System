import csv
import hashlib
import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.colors import LinearSegmentedColormap

from lib.alerts import AlertConfig
from lib.analysis import analyse_upload
from lib.csv_io import CLASSES, ValidationResult, validate_csv
from lib.evaluation import load_metrics, per_class_table
from lib.export import (
    alerts_csv,
    build_summary,
    report_html,
    results_csv,
    summary_csv,
)
from src.config import FS, MODELS_DIR
from theme import chart_colors, render_disclaimer, style_chart


PLAIN_LABELS = {
    "N": "Normal",
    "S": "Supraventricular",
    "V": "Ventricular",
    "F": "Fusion",
    "Q": "Unknown/Other",
}
SAMPLE_PATH = Path(__file__).parents[1] / "static" / "sample" / "sample_beats.csv"
SAMPLE_BYTES_KEY = "csv_upload_sample_bytes"
MAX_ALERT_CARDS = 10


@st.cache_data(show_spinner=False)
def _validate_upload(file_hash: str, _file_bytes: bytes) -> ValidationResult:
    return validate_csv(_file_bytes)


@st.cache_data(show_spinner="Analyzing beats with the saved model...")
def _analyse_upload(
    file_hash: str,
    alert_config: AlertConfig,
    _file_bytes: bytes,
) -> dict | None:
    validation = _validate_upload(file_hash, _file_bytes)
    return analyse_upload(validation, alert_config)


def _ratios_computed_from_file(file_bytes: bytes) -> bool:
    header = next(csv.reader(io.StringIO(file_bytes.decode("utf-8-sig"))), [])
    columns = {column.strip() for column in header}
    return not {"pre_over_local", "post_over_local"}.issubset(columns)


def _get_alert_config() -> AlertConfig:
    configured = st.session_state.get("alert_config")
    try:
        if configured is None:
            return AlertConfig()
        if isinstance(configured, dict):
            return AlertConfig(**configured)
        if isinstance(configured, AlertConfig):
            return configured
        raise TypeError("expected an AlertConfig or a dictionary of its values")
    except (TypeError, ValueError) as error:
        st.error(f"Alert settings are invalid: {error}.")
        st.stop()


def _plot_beat(signal: np.ndarray) -> plt.Figure:
    colors = chart_colors()
    seconds = (np.arange(len(signal)) - 100) / FS
    figure, axis = plt.subplots(figsize=(8, 3.2))
    axis.plot(seconds, signal, color=colors["primary"], linewidth=1.5)
    axis.axvline(
        0,
        color=colors["muted"],
        linestyle="--",
        linewidth=1,
        label="R peak (sample 100)",
    )
    axis.set_xlabel("Time from R peak (seconds)")
    axis.set_ylabel("Normalized amplitude")
    axis.set_title("Selected beat")
    axis.legend(frameon=False, loc="upper right")
    figure.tight_layout()
    style_chart(figure)
    return figure


def _plot_overview(signals: np.ndarray) -> plt.Figure:
    colors = chart_colors()
    seconds = (np.arange(signals.shape[1]) - 100) / FS
    figure, axis = plt.subplots(figsize=(8, 2.6))
    for index, signal in enumerate(signals):
        axis.plot(
            seconds,
            signal,
            color=colors["series"][index % len(colors["series"])],
            linewidth=0.9,
            alpha=0.8,
            label=f"Beat {index + 1}",
        )
    axis.axvline(0, color=colors["muted"], linestyle="--", linewidth=1)
    axis.set_xlabel("Time from R peak (seconds)")
    axis.set_ylabel("Normalized amplitude")
    axis.set_title(f"First {len(signals)} kept beats")
    axis.legend(frameon=False, ncol=min(len(signals), 5), fontsize=8)
    figure.tight_layout()
    style_chart(figure)
    return figure


def _plot_probabilities(probabilities: np.ndarray) -> plt.Figure:
    colors = chart_colors()
    figure, axis = plt.subplots(figsize=(7, 3.2))
    bars = axis.bar(CLASSES, probabilities, color=colors["series"])
    axis.set_ylim(0, 1.12)  # room for the label above a full bar
    axis.set_yticks(np.linspace(0, 1, 6))
    axis.set_ylabel("Probability")
    axis.set_title("Predicted class probabilities")
    for bar, probability in zip(bars, probabilities):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            f"{probability:.2f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    figure.tight_layout()
    style_chart(figure)
    return figure


def _plot_confusion(confusion: np.ndarray) -> plt.Figure:
    colors = chart_colors()
    color_map = LinearSegmentedColormap.from_list(
        "upload_confusion",
        colors["confusion"],
    )
    figure, axis = plt.subplots(figsize=(4.8, 3.8))
    image = axis.imshow(confusion, cmap=color_map)
    axis.set_xticks(range(len(CLASSES)), labels=CLASSES)
    axis.set_yticks(range(len(CLASSES)), labels=CLASSES)
    axis.set_xlabel("Predicted")
    axis.set_ylabel("Recorded")
    axis.set_title("Confusion matrix")
    threshold = float(np.max(confusion)) / 2 if np.size(confusion) else 0
    for row in range(len(CLASSES)):
        for column in range(len(CLASSES)):
            text_color = (
                colors["annotation_high"]
                if confusion[row, column] > threshold
                else colors["annotation_low"]
            )
            axis.text(
                column,
                row,
                str(int(confusion[row, column])),
                ha="center",
                va="center",
                color=text_color,
            )
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.tight_layout()
    style_chart(figure)
    return figure


render_disclaimer()
st.title("CSV Upload")

st.subheader("How to prepare your CSV")
st.caption("Each row is one heartbeat in the format expected by the saved model.")
st.markdown(
    """
    - Use one row per beat with signal columns `s0` through `s255` in order.
    - Include `pre_rr` and `post_rr` in seconds. `pre_over_local` and
      `post_over_local` are optional. `label`, `record`, `beat_id`, and
      `timestamp` are also optional.
    - Each beat must have 256 samples at 360 Hz, with the R peak at sample 100.
    - The file limit is 5,000 rows and 20 MB.

    If ratio columns are omitted, rows must be consecutive beats from one
    recording. The first 9 rows then have slightly different ratios than the
    training data because preceding beat history is not available.

    **The 0.5-40 Hz band-pass filter is not applied to uploads.** Very noisy
    signals may produce worse results.
    """
)

if not SAMPLE_PATH.is_file():
    st.error(f"Sample CSV is missing: {SAMPLE_PATH}.")
    st.stop()
sample_bytes = SAMPLE_PATH.read_bytes()
st.caption(
    "The sample file is also the template. A zero-filled blank template would "
    "be rejected because its signal is flat."
)
st.download_button(
    "Download sample CSV (also the template)",
    data=sample_bytes,
    file_name=SAMPLE_PATH.name,
    mime="text/csv",
)

uploaded = st.file_uploader("Upload ECG beats CSV", type=["csv"])
if st.button("Use the sample file"):
    st.session_state[SAMPLE_BYTES_KEY] = sample_bytes

if uploaded is not None:
    file_bytes = uploaded.getvalue()
    source_name = uploaded.name
elif st.session_state.get(SAMPLE_BYTES_KEY) is not None:
    file_bytes = bytes(st.session_state[SAMPLE_BYTES_KEY])
    source_name = SAMPLE_PATH.name
else:
    st.info("Upload a CSV or choose the sample file to see predictions.")
    st.stop()

file_hash = hashlib.sha256(file_bytes).hexdigest()
validation = _validate_upload(file_hash, file_bytes)
st.subheader("Validation report")
st.caption(
    f"{source_name}: {validation.n_rows_in:,} rows in, "
    f"{validation.n_rows_kept:,} kept."
)
for message in validation.errors:
    st.error(message)
for message in validation.warnings:
    st.warning(message)
if not validation.dropped.empty:
    with st.expander("Dropped rows and reasons"):
        st.dataframe(validation.dropped, hide_index=True, use_container_width=True)
if not validation.ok:
    st.stop()

alert_config = _get_alert_config()
analysis = _analyse_upload(file_hash, alert_config, file_bytes)
if analysis is None:
    st.error("This CSV could not be analyzed. Check its validation report and try again.")
    st.stop()
for message in analysis["errors"]:
    st.error(message)

if validation.labels is not None:
    st.caption("Recorded labels shown below come from your file and are not predictions.")

st.subheader("Beat plots")
st.caption("The selected beat and an overview of the first few kept beats.")
beat_index = st.selectbox(
    "Beat to inspect",
    options=list(range(validation.n_rows_kept)),
    format_func=lambda index: f"Beat {int(validation.kept_rows[index]) + 1}",
    key=f"csv_upload_beat_{file_hash[:12]}",
)
original_row = int(validation.kept_rows[beat_index]) + 1
st.caption(f"Original file data row, 1-based: {original_row}")
if validation.labels is not None:
    st.write(f"Recorded label (from your file): {validation.labels[beat_index]}")

beat_figure = _plot_beat(validation.X[beat_index])
st.pyplot(beat_figure, clear_figure=True)
plt.close(beat_figure)
overview_figure = _plot_overview(validation.X[: min(5, validation.n_rows_kept)])
st.pyplot(overview_figure, clear_figure=True)
plt.close(overview_figure)

st.subheader("Prediction")
st.caption("Probabilities are model outputs, not a medical assessment.")
predicted_class = str(analysis["predicted_class"][beat_index])
prediction_columns = st.columns(2)
prediction_columns[0].metric("Predicted class", PLAIN_LABELS[predicted_class])
prediction_columns[1].metric(
    "Confidence",
    f"{float(analysis['confidence'][beat_index]):.1%}",
)
st.caption(
    "Class codes: N Normal, S Supraventricular, V Ventricular, "
    "F Fusion, Q Unknown/Other."
)
probability_figure = _plot_probabilities(analysis["probabilities"][beat_index])
st.pyplot(probability_figure, clear_figure=True)
plt.close(probability_figure)

result_columns = [
    "beat_number",
    "predicted_class",
    "confidence",
    *(f"p_{class_name}" for class_name in CLASSES),
]
if validation.labels is not None:
    result_columns.extend(["recorded_label", "match"])
results_table = analysis["results_df"][result_columns].rename(
    columns={
        "predicted_class": "Predicted class",
        "confidence": "Confidence",
        **{f"p_{name}": f"P({name})" for name in CLASSES},
        "recorded_label": "Recorded label",
        "match": "Match",
    }
)
st.subheader("Beat predictions")
st.caption(
    "`beat_number` is the 1-based original file data row, excluding the header. "
    "It is not the position among kept rows; dropped rows are accounted for."
)
st.dataframe(results_table, hide_index=True, use_container_width=True)

st.subheader("Summary")
st.caption("Predicted beat counts and illustrative alert totals.")
count_columns = st.columns(len(CLASSES))
for column, class_name in zip(count_columns, CLASSES):
    column.metric(
        f"{class_name} · {PLAIN_LABELS[class_name]}",
        analysis["class_counts"][class_name],
    )

hr_stats = analysis["hr_stats"]
if hr_stats["min"] is not None:
    heart_rate_columns = st.columns(3)
    for column, title, stat in zip(
        heart_rate_columns,
        ("Minimum heart rate", "Mean heart rate", "Maximum heart rate"),
        ("min", "mean", "max"),
    ):
        column.metric(title, f"{hr_stats[stat]:.1f} bpm")
else:
    st.caption("Heart-rate statistics are unavailable because their calculation failed.")

alert_summary = analysis["alert_summary"]
st.caption(
    "Alerts by level: "
    f"info {alert_summary['info']}, warning {alert_summary['warning']}, "
    f"critical {alert_summary['critical']}."
)
if validation.n_rows_kept < validation.n_rows_in:
    st.warning(
        "Alerts use the kept rows in file order. Because rows were dropped, "
        "the ventricular-beat count may span gaps in the original recording."
    )
if analysis["alerts"]:
    level_icons = {"info": "ⓘ", "warning": "⚠", "critical": "‼"}
    for alert in analysis["alerts"][:MAX_ALERT_CARDS]:
        alert_row = int(validation.kept_rows[alert["beat_index"]]) + 1
        with st.container(border=True):
            st.markdown(
                f"**{level_icons[alert['level']]} {alert['level'].upper()}** "
                f"· beat_number {alert_row} · `{alert['rule']}`"
            )
            st.write(alert["message"])
    if len(analysis["alerts"]) > MAX_ALERT_CARDS:
        st.caption(
            f"Showing the first {MAX_ALERT_CARDS} of {len(analysis['alerts']):,} alerts. "
            "The alert log below has all of them."
        )
else:
    st.caption("No alert was triggered by the current illustrative rules.")

if validation.labels is not None and analysis["confusion"] is not None:
    st.subheader("Recorded labels compared with predictions")
    st.caption(
        "Rows are recorded labels and columns are predicted classes. "
        "A small set of beats says little about model quality."
    )
    if analysis["accuracy_vs_labels"] is not None:
        st.caption(
            f"Accuracy (secondary): {analysis['accuracy_vs_labels']:.1%}."
        )
    confusion_figure = _plot_confusion(analysis["confusion"])
    st.pyplot(confusion_figure, clear_figure=True)
    plt.close(confusion_figure)

st.subheader("Export")
st.caption("Reports are for demonstration, not clinical use.")
export_summary = build_summary(
    validation,
    analysis,
    alert_config,
    source_name,
    ratios_computed=_ratios_computed_from_file(file_bytes),
)

model_info = None
metrics_note = None
try:
    saved_metrics = load_metrics(MODELS_DIR / "cnn_metrics.json")
    chosen_variant = saved_metrics["chosen_variant"]
    chosen_seed = int(saved_metrics["chosen_seed"])
    chosen_run = next(
        run
        for run in saved_metrics["runs"]
        if run["variant"] == chosen_variant and int(run["seed"]) == chosen_seed
    )
    chosen_per_class = per_class_table(chosen_run)
    model_info = {"variant": chosen_variant, "seed": chosen_seed}
    metrics_note = {
        "sensitivity": {
            class_name: float(chosen_per_class.loc[class_name, "sensitivity"])
            for class_name in ("S", "F")
        }
    }
except FileNotFoundError:
    pass
except (KeyError, StopIteration, ValueError) as error:
    st.error(f"Chosen model metrics could not be added to the report: {error}")

export_columns = st.columns(2)
with export_columns[0]:
    st.download_button(
        "Download results CSV",
        data=results_csv(analysis["results_df"], export_summary),
        file_name="beats_results.csv",
        mime="text/csv",
    )
    st.download_button(
        "Download summary CSV",
        data=summary_csv(export_summary),
        file_name="session_summary.csv",
        mime="text/csv",
    )
with export_columns[1]:
    st.download_button(
        "Download alert log CSV",
        data=alerts_csv(analysis["alerts"], validation.kept_rows),
        file_name="alert_log.csv",
        mime="text/csv",
    )
    st.download_button(
        "Download session report (HTML)",
        data=report_html(
            export_summary,
            analysis["results_df"],
            analysis["alerts"],
            model_info,
            metrics_note,
            kept_rows=validation.kept_rows,
        ),
        file_name="session_report.html",
        mime="text/html",
    )
