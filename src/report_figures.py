"""Draw the report figures from the processed data and the saved metrics.

Run from the repo root, after the training scripts: python -m src.report_figures
"""
import json

import matplotlib
import numpy as np
import wfdb

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.config import FS, LEAD, MODELS_DIR, RAW_DIR, ROOT  # noqa: E402
from src.labels import CLASSES  # noqa: E402
from src.preprocess import bandpass  # noqa: E402
from src.robustness import GAP_SHARES, SNR_DB  # noqa: E402
from src.split import SPLITS, load_split  # noqa: E402
from src.train import plot_confusion  # noqa: E402

REPORTS = ROOT / "reports"
COLORS = ["#000055", "#4B55B8", "#8D94D4", "#5F6B7A", "#B9BDDD", "#2A2D52"]
MARKERS = ["o", "s", "^", "D"]


def read(name):
    return json.loads((MODELS_DIR / name).read_text())


def save(fig, name):
    fig.tight_layout()
    fig.savefig(REPORTS / name, dpi=180)
    plt.close(fig)


def class_counts():
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    for i, split in enumerate(SPLITS):
        counts = np.bincount(load_split(split)[1], minlength=len(CLASSES))
        bars = ax.bar(np.arange(len(CLASSES)) + (i - 1) * 0.27, counts, 0.27, color=COLORS[i],
                      label={"train": "Training", "val": "Validation", "test": "Test"}[split])
        ax.bar_label(bars, [f"{c:,}" for c in counts], fontsize=6.5, padding=1)
    ax.set_yscale("log")
    ax.set_ylim(1, 2e5)
    ax.set_xticks(range(len(CLASSES)), CLASSES)
    ax.set_ylabel("Beats (log scale)")
    ax.legend(frameon=False, ncol=3, fontsize=8)
    save(fig, "class_counts.png")


def noise_example(record=105, seconds=8):
    """The stretch of the record with the most signal-quality marks."""
    path = str(RAW_DIR / str(record))
    raw = wfdb.read_record(path, layout="uniform", channel_names=[LEAD]).signals.values[:, 0]
    notes = wfdb.read_annotations(path, annotator="atr")
    marks = np.asarray(notes.sample)[np.asarray(notes.symbol) == "~"]
    size = seconds * FS
    start = int(max(marks, key=lambda m: ((marks >= m) & (marks < m + size)).sum()))
    start = min(start, len(raw) - size)
    t = np.arange(size) / FS
    fig, axes = plt.subplots(2, 1, figsize=(7.5, 3.8), sharex=True)
    axes[0].plot(t, raw[start:start + size], color=COLORS[3], lw=0.8)
    axes[0].set_title(f"Record {record}, raw signal", fontsize=9)
    axes[1].plot(t, bandpass(raw)[start:start + size], color=COLORS[0], lw=0.8)
    axes[1].set_title("After the 0.5 to 40 Hz filter", fontsize=9)
    axes[1].set_xlabel("Seconds")
    for ax in axes:
        ax.set_ylabel("mV")
    save(fig, "noise_example.png")


def model_comparison():
    cnn = read("cnn_metrics.json")
    names, means, stds = ["Always normal"], [cnn["majority_baseline"]["macro_f1"]], [0]
    for variant in ("plain", "weights", "smote"):
        scores = [r["test"]["macro_f1"] for r in cnn["runs"] if r["variant"] == variant]
        names.append(f"CNN ({variant})")
        means.append(np.mean(scores))
        stds.append(np.std(scores, ddof=1))
    for entry in read("classical_metrics.json"):
        names.append(entry["name"])
        means.append(entry["macro_f1_mean"])
        stds.append(entry["macro_f1_std"])
    colors = [COLORS[4]] + [COLORS[1]] * 3 + [COLORS[0]] * (len(names) - 4)
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    spots = np.arange(len(names))[::-1]
    ax.barh(spots, means, xerr=stds, color=colors, capsize=3)
    for spot, mean, std in zip(spots, means, stds):
        ax.text(mean + std + 0.006, spot, f"{mean:.3f}", va="center", fontsize=8)
    ax.set_yticks(spots, names, fontsize=8)
    ax.set_xlim(0, 0.52)
    ax.set_xlabel("Test macro-F1 (mean of three seeds)")
    save(fig, "model_comparison.png")


def patients():
    tables = read("per_patient_metrics.json")
    order = [r["record"] for r in sorted(tables["CNN"], key=lambda r: r["macro_f1_present"])]
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    for i, name in enumerate(("CNN", "Logistic regression")):
        scores = {r["record"]: r["macro_f1_present"] for r in tables[name]}
        ax.bar(np.arange(len(order)) + (i - 0.5) * 0.4, [scores[r] for r in order], 0.4,
               color=COLORS[2 * i], label=name)
    ax.set_xticks(range(len(order)), order, rotation=90, fontsize=8)
    ax.set_ylim(0, 1.15)
    ax.set_xlabel("Test record")
    ax.set_ylabel("Macro-F1, classes present")
    ax.legend(frameon=False, ncol=2, fontsize=8)
    save(fig, "patients.png")


def robustness():
    rows = read("robustness_metrics.json")
    models = list(dict.fromkeys(r["model"] for r in rows))
    clean = {r["model"]: r["macro_f1"] for r in rows if r["test"] == "clean"}
    panels = [
        ("noise", None, SNR_DB, ["none"] + [str(s) for s in SNR_DB], "Signal-to-noise ratio (dB)", "Added noise"),
        ("gap", "flat", GAP_SHARES, ["0%"] + [f"{s:.0%}" for s in GAP_SHARES], "Share of beat removed", "Lost signal, flat fill"),
        ("gap", "interpolate", GAP_SHARES, ["0%"] + [f"{s:.0%}" for s in GAP_SHARES], "Share of beat removed", "Lost signal, straight line"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.5), sharey=True)
    for ax, (test, fill, levels, ticks, xlabel, title) in zip(axes, panels):
        for i, model in enumerate(models):
            groups = [[r["macro_f1"] for r in rows if (r["test"], r["fill"], r["level"], r["model"]) == (test, fill, level, model)]
                      for level in levels]
            ax.errorbar(range(len(ticks)), [clean[model]] + [np.mean(g) for g in groups],
                        yerr=[0] + [np.std(g, ddof=1) for g in groups],
                        color=COLORS[i], marker=MARKERS[i], ms=4, lw=1.4, capsize=2, label=model)
        ax.set_xticks(range(len(ticks)), ticks, fontsize=8)
        ax.set_xlabel(xlabel)
        ax.set_title(title, fontsize=9)
    axes[0].set_ylim(0, 0.5)
    axes[0].set_ylabel("Test macro-F1")
    axes[0].legend(frameon=False, fontsize=7, loc="lower left")
    save(fig, "robustness.png")


def main() -> None:
    REPORTS.mkdir(exist_ok=True)
    class_counts()
    noise_example()
    model_comparison()
    patients()
    robustness()
    for entry in read("classical_metrics.json"):
        if entry["best_variant"]:
            slug = entry["model"].lower().replace(" ", "_")
            plot_confusion(entry["confusion"], f"{entry['name']}, test patients", REPORTS / f"{slug}_confusion.png")
    print("figures saved in", REPORTS)


if __name__ == "__main__":
    main()
