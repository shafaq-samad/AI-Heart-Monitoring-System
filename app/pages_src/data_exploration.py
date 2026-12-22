import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import wfdb

from lib.exploration import (
    class_counts_by_record,
    class_counts_by_split,
    example_beats,
    imbalance_ratio,
)
from lib.model_io import load_beats
from src.config import FS, LEAD, RAW_DIR, ROOT
from src.labels import CLASSES
from src.preprocess import bandpass
from src.split import ALL_RECORDS, DROPPED, PACED, SAME_SUBJECT, SPLITS
from theme import apply_theme, chart_colors, render_disclaimer, style_chart


def _patient_count(record_ids: np.ndarray) -> int:
    subjects = set(int(record_id) for record_id in record_ids)
    for first, second in SAME_SUBJECT:
        if first in subjects or second in subjects:
            subjects.discard(first)
            subjects.discard(second)
            subjects.add(first)
    return len(subjects)


def _plot_split_counts(counts: pd.DataFrame) -> plt.Figure:
    colors = chart_colors()
    figure, axis = plt.subplots(figsize=(9, 4))
    counts[CLASSES].plot(
        kind="bar",
        ax=axis,
        color=colors["series"],
        width=0.72,
    )
    axis.set_title("Beat counts by split and AAMI class")
    axis.set_xlabel("")
    axis.set_ylabel("Beats")
    axis.tick_params(axis="x", rotation=0)
    axis.set_axisbelow(True)
    axis.legend(title="AAMI class", ncols=len(CLASSES), frameon=False)
    figure.tight_layout()
    style_chart(figure)
    return figure


def _plot_log_counts(counts: pd.Series) -> plt.Figure:
    colors = chart_colors()
    figure, axis = plt.subplots(figsize=(8, 3.8))
    axis.bar(CLASSES, counts.reindex(CLASSES), color=colors["series"])
    axis.set_yscale("log")
    axis.set_title("Training beats per class, logarithmic scale")
    axis.set_ylabel("Beats")
    axis.set_axisbelow(True)
    figure.tight_layout()
    style_chart(figure)
    return figure


def _plot_example_beats(examples: dict[str, np.ndarray]) -> plt.Figure:
    colors = chart_colors()
    figure, axes = plt.subplots(
        len(CLASSES),
        3,
        figsize=(12, 12),
        sharex=True,
        squeeze=False,
    )
    for row_index, class_name in enumerate(CLASSES):
        class_examples = examples.get(class_name, np.empty((0, 256)))
        for column_index, axis in enumerate(axes[row_index]):
            if column_index >= len(class_examples):
                axis.set_visible(False)
                continue
            signal = np.asarray(class_examples[column_index]).reshape(-1)
            times = (np.arange(len(signal)) - 100) / FS
            axis.plot(times, signal, color=colors["series"][row_index], linewidth=1)
            axis.axvline(0, color=colors["muted"], linestyle="--", linewidth=0.8)
            if column_index == 0:
                axis.set_ylabel(class_name)
            if row_index == len(CLASSES) - 1:
                axis.set_xlabel("Seconds from R peak")
    figure.suptitle("Example normalized beats by AAMI class", y=1.01)
    figure.tight_layout()
    style_chart(figure)
    return figure


def _plot_record_mix(record_counts: pd.DataFrame) -> plt.Figure:
    colors = chart_colors()
    record_frame = record_counts.set_index("record")
    percentages = record_frame[CLASSES].div(record_frame["total"], axis=0) * 100
    figure, axis = plt.subplots(figsize=(12, 4.5))
    percentages.plot(
        kind="bar",
        stacked=True,
        ax=axis,
        color=colors["series"],
        width=0.85,
    )
    axis.set_title("Class mix by record")
    axis.set_xlabel("Record")
    axis.set_ylabel("Share of beats (%)")
    axis.set_ylim(0, 100)
    axis.tick_params(axis="x", rotation=90, labelsize=7)
    axis.set_axisbelow(True)
    axis.legend(title="AAMI class", ncols=len(CLASSES), frameon=False)
    figure.tight_layout()
    style_chart(figure)
    return figure


@st.cache_data(show_spinner="Loading a noise-marked ECG segment...")
def _load_noise_segment() -> tuple[int, int, int, np.ndarray, np.ndarray]:
    for record_id in ALL_RECORDS:
        base = RAW_DIR / str(record_id)
        if not base.with_suffix(".hea").is_file():
            continue
        annotations = wfdb.read_annotations(str(base), annotator="atr")
        marker_indices = np.flatnonzero(np.asarray(annotations.symbol) == "~")
        if not len(marker_indices):
            continue
        marker_sample = int(annotations.sample[marker_indices[0]])
        data = wfdb.read_record(
            str(base),
            layout="uniform",
            channel_names=[LEAD],
        )
        signal = np.asarray(data.signals.values[:, 0], dtype=np.float64)
        filtered = bandpass(signal)
        start = max(0, marker_sample - 2 * FS)
        end = min(len(signal), marker_sample + 2 * FS)
        return record_id, marker_sample, start, signal[start:end], filtered[start:end]
    raise FileNotFoundError("No raw record with a signal-quality marker was found.")


apply_theme()
render_disclaimer()
st.title("Data Exploration")
st.caption("What is in the processed MIT-BIH data and how it was prepared.")

X, y, _, record = load_beats()
record_ids = np.unique(record).astype(int)
counts_by_split = class_counts_by_split(y, record, SPLITS)
counts_by_record = class_counts_by_record(y, record)

st.subheader("Dataset summary")
st.caption("MIT-BIH Arrhythmia Database, two-lead ECG recordings sampled at 360 Hz.")
downloaded_records = (
    sorted(int(path.stem) for path in RAW_DIR.glob("*.hea"))
    if RAW_DIR.is_dir()
    else []
)
summary = st.columns(4)
summary[0].metric(
    "Records downloaded",
    str(len(downloaded_records)) if downloaded_records else "Unavailable",
)
summary[1].metric("Records used", f"{len(record_ids)}")
summary[2].metric("Patients represented", f"{_patient_count(record_ids)}")
summary[3].metric("Processed beats", f"{len(y):,}")
st.caption(
    "Excluded from modeling: paced records "
    f"{', '.join(map(str, PACED))}; record {', '.join(map(str, DROPPED))} is omitted "
    "because it shares a subject with retained record 202."
)

st.subheader("Beat counts per class and split")
st.caption(
    "The split is by patient record, never by beat. The larger test split follows "
    "the standard DS1/DS2 patient split."
)
st.dataframe(counts_by_split, width="stretch")
split_figure = _plot_split_counts(counts_by_split)
st.pyplot(split_figure, clear_figure=True)
plt.close(split_figure)

st.subheader("Class imbalance")
st.caption("Training counts and ratios show how strongly normal beats dominate.")
training_counts = counts_by_split.loc["train", CLASSES].astype(int)
ratios = imbalance_ratio(training_counts)
ratio_table = pd.DataFrame(
    {
        "Class": CLASSES,
        "Training beats": [int(training_counts[class_name]) for class_name in CLASSES],
        "Majority-to-class ratio": [
            "unbounded" if np.isinf(ratios[class_name]) else f"{ratios[class_name]:,.1f}:1"
            for class_name in CLASSES
        ],
    }
)
st.dataframe(ratio_table, hide_index=True, width="stretch")
log_figure = _plot_log_counts(training_counts)
st.pyplot(log_figure, clear_figure=True)
plt.close(log_figure)
q_counts = counts_by_split["Q"].astype(int)
with st.container(border=True):
    st.markdown(
        "**Q class limitation.** Q has too few beats for a reliable number: "
        f"train {q_counts['train']}, validation {q_counts['val']}, "
        f"test {q_counts['test']}."
    )

st.subheader("Example heartbeats")
st.caption(
    "Three deterministic examples per available class. Each beat is centered on "
    "its R peak at sample 100."
)
examples = example_beats(X, y, n_per_class=3, seed=0)
example_figure = _plot_example_beats(examples)
st.pyplot(example_figure, clear_figure=True)
plt.close(example_figure)
beat_examples_image = ROOT / "reports" / "beat_examples.png"
if beat_examples_image.is_file():
    with st.expander("Previously saved beat examples"):
        st.image(str(beat_examples_image), width="stretch")

st.subheader("Differences between patients")
st.caption(
    "Some records contain very few abnormal beats, while others contain many. "
    "This is why the split stays patient-wise."
)
mix_figure = _plot_record_mix(counts_by_record)
st.pyplot(mix_figure, clear_figure=True)
plt.close(mix_figure)

st.subheader("Noise and filtering")
st.caption(
    "The pipeline applies a third-order 0.5-40 Hz zero-phase band-pass, then "
    "normalizes each beat by its own mean and standard deviation."
)
if not RAW_DIR.is_dir():
    st.info("Raw records are unavailable, so the raw-versus-filtered comparison is skipped.")
else:
    try:
        noise_record, marker_sample, segment_start, raw_segment, filtered_segment = (
            _load_noise_segment()
        )
    except FileNotFoundError as error:
        st.info(f"Raw-versus-filtered comparison skipped: {error}")
    else:
        times = (
            np.arange(segment_start, segment_start + len(raw_segment)) - marker_sample
        ) / FS
        noise_figure, axes = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
        colors = chart_colors()
        axes[0].plot(times, raw_segment, color=colors["muted"], linewidth=0.8)
        axes[0].set_title(
            f"Record {noise_record}, raw signal near a signal-quality marker"
        )
        axes[0].set_ylabel("Amplitude")
        axes[1].plot(times, filtered_segment, color=colors["primary"], linewidth=0.8)
        axes[1].set_title("Same segment after the project band-pass filter")
        axes[1].set_ylabel("Amplitude")
        axes[1].set_xlabel("Seconds from signal-quality marker")
        for axis in axes:
            axis.set_axisbelow(True)
        noise_figure.tight_layout()
        style_chart(noise_figure)
        st.pyplot(noise_figure, clear_figure=True)
        plt.close(noise_figure)

st.subheader("Synthetic data")
st.caption(
    "SMOTE is applied only to training data and is never applied to validation or test data."
)
