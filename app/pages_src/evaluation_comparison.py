import matplotlib

matplotlib.use("Agg")
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from lib.evaluation import (
    confusion_array,
    load_classical_entries,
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
from lib.model_io import get_split_indices, load_beats, load_model
from lib.predict import predict_beats, time_per_beat_ms
from src.config import MODELS_DIR
from src.labels import CLASSES
from theme import apply_theme, chart_colors, render_disclaimer, style_chart

METRICS_PATH = MODELS_DIR / "cnn_metrics.json"
CLASSICAL_PATH = MODELS_DIR / "classical_metrics.json"
PATIENT_PATH = MODELS_DIR / "per_patient_metrics.json"
ROBUSTNESS_PATH = MODELS_DIR / "robustness_metrics.json"
MARKERS = ("o", "s", "^", "D")


def _format_mean_std(mean: float, std: float) -> str:
    return f"{mean:.3f} ± {std:.3f}"


def _headline_rows(
    metrics: dict,
    variant_summary: pd.DataFrame,
    classical: pd.DataFrame | None,
) -> pd.DataFrame:
    baseline = metrics["majority_baseline"]
    rows = [
        {
            "Model": "Majority baseline",
            "Validation macro-F1": "Not applicable",
            "Test macro-F1": f"{baseline['macro_f1']:.3f}",
            "Test macro-F1 N/S/V/F": f"{baseline['macro_f1_nsvf']:.3f}",
            "Test accuracy": f"{baseline['accuracy']:.3f}",
        }
    ]
    for _, summary in variant_summary.iterrows():
        rows.append(
            {
                "Model": f"CNN {summary['variant']}",
                "Validation macro-F1": _format_mean_std(
                    summary["val_f1_mean"],
                    summary["val_f1_std"],
                ),
                "Test macro-F1": _format_mean_std(
                    summary["macro_f1_mean"],
                    summary["macro_f1_std"],
                ),
                "Test macro-F1 N/S/V/F": _format_mean_std(
                    summary["macro_f1_nsvf_mean"],
                    summary["macro_f1_nsvf_std"],
                ),
                "Test accuracy": _format_mean_std(
                    summary["accuracy_mean"],
                    summary["accuracy_std"],
                ),
            }
        )
    if classical is None:
        rows.append(
            {
                "Model": "Waiting for classical model results",
                "Validation macro-F1": "Not provided",
                "Test macro-F1": "Not provided",
                "Test macro-F1 N/S/V/F": "Not provided",
                "Test accuracy": "Not provided",
            }
        )
    else:
        if "best_variant" in classical:
            classical = classical[classical["best_variant"]]
        spread = "macro_f1_mean" in classical and "val_f1_mean" in classical
        for _, result in classical.iterrows():
            rows.append(
                {
                    "Model": result["name"],
                    "Validation macro-F1": (
                        _format_mean_std(result["val_f1_mean"], result["val_f1_std"])
                        if spread
                        else "Not provided"
                    ),
                    "Test macro-F1": (
                        _format_mean_std(result["macro_f1_mean"], result["macro_f1_std"])
                        if spread
                        else f"{result['macro_f1']:.3f}"
                    ),
                    "Test macro-F1 N/S/V/F": f"{result['macro_f1_nsvf']:.3f}",
                    "Test accuracy": f"{result['accuracy']:.3f}",
                }
            )
    return pd.DataFrame(rows)


def _plot_per_class(table: pd.DataFrame) -> plt.Figure:
    colors = chart_colors()
    figure, axis = plt.subplots(figsize=(9, 4))
    positions = np.arange(len(CLASSES))
    width = 0.36
    axis.bar(
        positions - width / 2,
        table.loc[CLASSES, "sensitivity"],
        width,
        color=colors["series"][0],
        label="Sensitivity",
    )
    axis.bar(
        positions + width / 2,
        table.loc[CLASSES, "precision"],
        width,
        color=colors["series"][1],
        label="Precision",
    )
    axis.set_xticks(positions, CLASSES)
    axis.set_ylim(0, 1)
    axis.set_ylabel("Score")
    axis.set_title("Chosen CNN test performance by class")
    axis.set_axisbelow(True)
    axis.legend(frameon=False)
    figure.tight_layout()
    style_chart(figure)
    return figure


def _plot_confusion(cm: np.ndarray, title: str, decimals: bool = False) -> plt.Figure:
    colors = chart_colors()
    color_map = LinearSegmentedColormap.from_list(
        "navcorp_confusion",
        colors["confusion"],
    )
    figure, axis = plt.subplots(figsize=(5.4, 4.7))
    image = axis.imshow(cm, cmap=color_map, vmin=0)
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    axis.set_xticks(np.arange(len(CLASSES)), CLASSES)
    axis.set_yticks(np.arange(len(CLASSES)), CLASSES)
    axis.set_xlabel("Predicted class")
    axis.set_ylabel("True class")
    axis.set_title(title)
    threshold = float(np.max(cm)) / 2 if np.size(cm) else 0
    for row in range(len(CLASSES)):
        for column in range(len(CLASSES)):
            text = f"{cm[row, column]:.2f}" if decimals else f"{int(cm[row, column]):,}"
            axis.text(
                column,
                row,
                text,
                ha="center",
                va="center",
                color=(
                    colors["annotation_high"]
                    if cm[row, column] > threshold
                    else colors["annotation_low"]
                ),
                fontsize=8,
            )
    figure.tight_layout()
    style_chart(figure)
    return figure


def _plot_seed_variance(summary: pd.DataFrame) -> plt.Figure:
    colors = chart_colors()
    figure, axis = plt.subplots(figsize=(8, 3.8))
    axis.bar(
        summary["variant"],
        summary["macro_f1_mean"],
        yerr=summary["macro_f1_std"].fillna(0),
        color=colors["series"][: len(summary)],
        capsize=5,
    )
    axis.set_ylabel("Test macro-F1")
    axis.set_title("Mean and standard deviation across seeds")
    axis.set_axisbelow(True)
    figure.tight_layout()
    style_chart(figure)
    return figure


def _plot_patients(table: pd.DataFrame, model: str) -> plt.Figure:
    colors = chart_colors()
    ordered = table.sort_values("macro_f1_present")
    figure, axis = plt.subplots(figsize=(10, 3.8))
    axis.bar(ordered["record"].astype(str), ordered["macro_f1_present"], color=colors["series"][0])
    axis.set_ylim(0, 1)
    axis.set_xlabel("Test record")
    axis.set_ylabel("Macro-F1")
    axis.set_title(f"{model}: score for each test patient")
    axis.tick_params(axis="x", rotation=90)
    axis.set_axisbelow(True)
    figure.tight_layout()
    style_chart(figure)
    return figure


def _plot_curves(
    curves: pd.DataFrame,
    clean: pd.Series,
    clean_label: str,
    level_labels: dict,
    xlabel: str,
    title: str,
) -> plt.Figure:
    """Score against damage level, with the undamaged score as the first point."""
    colors = chart_colors()
    figure, axis = plt.subplots(figsize=(6, 4))
    ticks = [clean_label, *level_labels.values()]
    for index, (model, group) in enumerate(curves.groupby("model", sort=False)):
        group = group.set_index("level").loc[list(level_labels)]
        axis.errorbar(
            range(len(ticks)),
            [clean[model], *group["mean"]],
            yerr=[0, *group["std"]],
            color=colors["series"][index],
            marker=MARKERS[index],
            linewidth=1.8,
            capsize=3,
            label=model,
        )
    axis.set_xticks(range(len(ticks)), ticks)
    axis.set_ylim(0, 0.6)
    axis.set_xlabel(xlabel)
    axis.set_ylabel("Test macro-F1")
    axis.set_title(title)
    axis.legend(frameon=False, fontsize=8)
    figure.tight_layout()
    style_chart(figure)
    return figure


@st.cache_data(show_spinner="Measuring model prediction time...")
def _measure_test_time() -> float:
    X, _, rr, records = load_beats()
    test_indices = get_split_indices(records)["test"][:300]
    return time_per_beat_ms(
        load_model(),
        X[test_indices],
        rr[test_indices],
        n=300,
    )


@st.cache_data(show_spinner="Rechecking the full test split...")
def _verify_full_test(
    variant: str,
    seed: int,
) -> tuple[np.ndarray, bool]:
    metrics = load_metrics(METRICS_PATH)
    saved_run = next(
        run
        for run in metrics["runs"]
        if run["variant"] == variant and int(run["seed"]) == int(seed)
    )
    X, y, rr, records = load_beats()
    test_indices = get_split_indices(records)["test"]
    prediction = predict_beats(X[test_indices], rr[test_indices])
    verified = np.zeros((len(CLASSES), len(CLASSES)), dtype=np.int64)
    np.add.at(verified, (y[test_indices], prediction["predicted_index"]), 1)
    return verified, np.array_equal(verified, confusion_array(saved_run))


apply_theme()
render_disclaimer()
st.title("Evaluation and Comparison")
st.caption("How the CNN performs across the saved patient-wise test split.")

try:
    metrics = load_metrics(METRICS_PATH)
except FileNotFoundError as error:
    st.error(str(error))
    st.stop()

try:
    classical_results = load_classical_results(CLASSICAL_PATH)
    classical_entries = load_classical_entries(CLASSICAL_PATH)
    patient_tables = load_per_patient(PATIENT_PATH)
    robustness = load_robustness(ROBUSTNESS_PATH)
except (KeyError, OSError, ValueError) as error:
    st.error(f"Saved results could not be read: {error}")
    st.stop()

runs = metrics["runs"]
runs_df = runs_dataframe(metrics)
variant_summary = summarise_by_variant(runs_df)
chosen_variant = metrics["chosen_variant"]
chosen_seed = int(metrics["chosen_seed"])
chosen_run = next(
    run
    for run in runs
    if run["variant"] == chosen_variant and int(run["seed"]) == chosen_seed
)
chosen_test = chosen_run["test"]
chosen_table = per_class_table(chosen_run)

st.subheader("How to read this page")
st.caption(
    "Macro-F1 gives each class equal weight. Accuracy is dominated by class N, "
    "so it is shown only as secondary information. The chosen variant and seed "
    "were selected on validation macro-F1, never on test performance."
)

st.subheader("Headline comparison")
st.caption("F1 values with ± are the mean and standard deviation over three seeds.")
headline = _headline_rows(metrics, variant_summary, classical_results)
st.dataframe(headline, hide_index=True, width="stretch")
if classical_results is None:
    st.caption(
        "Classical results are not present yet. "
        "Run python -m src.classical to create them."
    )
elif "macro_f1_mean" in classical_results:
    st.caption(
        "Each classical model is shown with the imbalance method that did best on the "
        "validation patients. Its N/S/V/F score and accuracy are from the first seed."
    )
    with st.expander("All classical models and imbalance methods"):
        st.dataframe(
            classical_results[
                [
                    "model",
                    "variant",
                    "val_f1_mean",
                    "macro_f1_mean",
                    "macro_f1_std",
                    *(f"{name}_sensitivity" for name in CLASSES),
                ]
            ].round(3),
            hide_index=True,
            width="stretch",
        )

st.subheader("Chosen model")
st.caption("The stored choice is based on mean validation macro-F1 across seeds.")
chosen_columns = st.columns(4)
chosen_columns[0].metric("Variant and seed", f"{chosen_variant}, {chosen_seed}")
chosen_columns[1].metric("Test macro-F1", f"{chosen_test['macro_f1']:.3f}")
chosen_columns[2].metric("Test macro-F1 N/S/V/F", f"{chosen_test['macro_f1_nsvf']:.3f}")
chosen_columns[3].metric("Test accuracy", f"{chosen_test['accuracy']:.1%}")
s_sensitivity = float(chosen_table.loc["S", "sensitivity"])
v_sensitivity = float(chosen_table.loc["V", "sensitivity"])
f_sensitivity = float(chosen_table.loc["F", "sensitivity"])
st.write(
    f"On this test split, it detects {s_sensitivity:.1%} of S beats, "
    f"{v_sensitivity:.1%} of V beats, and {f_sensitivity:.1%} of F beats."
)

st.subheader("Per-class sensitivity and precision")
st.caption("Sensitivity is the share of recorded beats in a class detected by the model.")
per_class_column, chart_column = st.columns([1, 1.4])
with per_class_column:
    st.dataframe(chosen_table, width="stretch")
with chart_column:
    class_figure = _plot_per_class(chosen_table)
    st.pyplot(class_figure, clear_figure=True)
    plt.close(class_figure)

st.subheader("Confusion matrix")
st.caption("Counts are shown with true classes as rows and predicted classes as columns.")
inspectable_runs = [*runs, *classical_entries]
run_labels = [
    *(f"CNN {run['variant']} · seed {run['seed']}" for run in runs),
    *(entry["name"] for entry in classical_entries),
]
default_run_index = next(
    index
    for index, run in enumerate(runs)
    if run["variant"] == chosen_variant and int(run["seed"]) == chosen_seed
)
selected_run_index = st.selectbox(
    "Run to inspect",
    options=list(range(len(inspectable_runs))),
    index=default_run_index,
    format_func=lambda index: run_labels[index],
)
selected_run = inspectable_runs[selected_run_index]
counts_matrix = confusion_array(selected_run)
normalized_matrix = normalise_rows(counts_matrix)
counts_column, normalized_column = st.columns(2)
with counts_column:
    counts_figure = _plot_confusion(counts_matrix, "Counts")
    st.pyplot(counts_figure, clear_figure=True)
    plt.close(counts_figure)
with normalized_column:
    normalized_figure = _plot_confusion(
        normalized_matrix,
        "Row-normalized",
        decimals=True,
    )
    st.pyplot(normalized_figure, clear_figure=True)
    plt.close(normalized_figure)

st.subheader("Results across seeds")
st.caption("The intervals below show one standard deviation across three seeds.")
st.dataframe(variant_summary, hide_index=True, width="stretch")
variance_figure = _plot_seed_variance(variant_summary)
st.pyplot(variance_figure, clear_figure=True)
plt.close(variance_figure)
variant_intervals = {
    row["variant"]: (
        row["macro_f1_mean"] - row["macro_f1_std"],
        row["macro_f1_mean"] + row["macro_f1_std"],
    )
    for _, row in variant_summary.iterrows()
}
overlapping_pairs = []
variant_names = list(variant_intervals)
for first_index, first_name in enumerate(variant_names):
    for second_name in variant_names[first_index + 1 :]:
        first_low, first_high = variant_intervals[first_name]
        second_low, second_high = variant_intervals[second_name]
        if max(first_low, second_low) <= min(first_high, second_high):
            overlapping_pairs.append(f"{first_name} and {second_name}")
if overlapping_pairs:
    st.caption(
        "Mean ± 1 SD ranges overlap for "
        + ", ".join(overlapping_pairs)
        + "; these three seeds do not establish a clear winner."
    )
else:
    st.caption("Mean ± 1 SD ranges do not overlap for these variants.")

st.subheader("Rare-class failures")
st.caption("Low sensitivity and low test support are reported, not hidden.")
low_support = low_support_classes(chosen_run, min_beats=30)
low_sensitivity = [
    class_name
    for class_name in CLASSES
    if float(chosen_table.loc[class_name, "sensitivity"]) < 0.5
]
warning_items = []
for class_name in low_sensitivity:
    warning_items.append(
        f"{class_name}: sensitivity "
        f"{chosen_table.loc[class_name, 'sensitivity']:.1%}."
    )
for class_name in low_support:
    warning_items.append(
        f"{class_name}: only {int(chosen_table.loc[class_name, 'beats'])} test beats, "
        "too few to judge reliably."
    )
with st.container(border=True):
    if warning_items:
        st.markdown("**Results that need caution**")
        for item in warning_items:
            st.write(f"- {item}")
    else:
        st.write("No classes meet the current low-sensitivity or low-support flags.")

st.subheader("Differences between patients")
if patient_tables is None:
    st.caption("No saved results yet. Run python -m src.robustness to create them.")
else:
    st.caption(
        "Each patient is scored only on the classes they have. "
        "An empty sensitivity means the patient has no beats of that class."
    )
    patient_model = st.selectbox("Model", options=list(patient_tables), key="patient_model")
    patient_table = patient_tables[patient_model]
    patient_figure = _plot_patients(patient_table, patient_model)
    st.pyplot(patient_figure, clear_figure=True)
    plt.close(patient_figure)
    with st.expander("Table of all test patients"):
        st.dataframe(patient_table.round(3), hide_index=True, width="stretch")

st.subheader("Noise and lost signal")
if robustness is None:
    st.caption("No saved results yet. Run python -m src.robustness to create them.")
else:
    st.caption(
        "Simulated damage to the test recordings. The models were not retrained. "
        "Bars show one standard deviation over three seeds."
    )
    clean_scores = robustness[robustness["test"] == "clean"].set_index("model")["macro_f1"]
    snr_levels = sorted(robustness.loc[robustness["test"] == "noise", "level"].unique(), reverse=True)
    gap_levels = sorted(robustness.loc[robustness["test"] == "gap", "level"].unique())
    gap_fill = st.radio(
        "How the lost signal is filled",
        options=["interpolate", "flat"],
        format_func={"interpolate": "Straight line", "flat": "Flat"}.get,
        horizontal=True,
    )
    noise_column, gap_column = st.columns(2)
    with noise_column:
        noise_figure = _plot_curves(
            robustness_curve(robustness, "noise"),
            clean_scores,
            "None",
            {level: f"{level:.0f}" for level in snr_levels},
            "Signal-to-noise ratio (dB), lower is noisier",
            "Added noise",
        )
        st.pyplot(noise_figure, clear_figure=True)
        plt.close(noise_figure)
    with gap_column:
        gap_figure = _plot_curves(
            robustness_curve(robustness, "gap", fill=gap_fill),
            clean_scores,
            "0%",
            {level: f"{level:.0%}" for level in gap_levels},
            "Share of each beat removed",
            "Lost signal",
        )
        st.pyplot(gap_figure, clear_figure=True)
        plt.close(gap_figure)

st.subheader("Classification time per beat")
st.caption("Measures prediction time on up to 300 test beats; this does not retrain the model.")
if st.button("Measure classification time"):
    try:
        elapsed_ms = _measure_test_time()
    except FileNotFoundError as error:
        st.error(str(error))
    else:
        st.metric("Average prediction time", f"{elapsed_ms:.3f} ms per beat")

st.subheader("Verify against saved metrics")
st.caption("Re-runs the selected CNN on the full test split and compares the resulting confusion counts.")
if st.button("Verify chosen model against saved test metrics"):
    try:
        verified_matrix, matches = _verify_full_test(chosen_variant, chosen_seed)
    except FileNotFoundError as error:
        st.error(str(error))
    else:
        if matches:
            st.success("The recomputed confusion matrix matches the saved metrics.")
        else:
            st.warning("The recomputed confusion matrix does not match the saved metrics.")
            actual_figure = _plot_confusion(verified_matrix, "Recomputed counts")
            st.pyplot(actual_figure, clear_figure=True)
            plt.close(actual_figure)
