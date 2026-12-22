"""Helpers for reading and comparing saved model evaluation metrics."""
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.labels import CLASSES

TRAINING_COMMAND = r".\.venv\Scripts\python.exe -m src.train"
METRIC_NAMES = ("macro_f1", "macro_f1_nsvf", "accuracy")
CLASSICAL_EXTRAS = (
    "model",
    "variant",
    "best_variant",
    "val_f1_mean",
    "val_f1_std",
    "macro_f1_mean",
    "macro_f1_std",
    "time_per_beat_ms",
)


def load_metrics(path: str | Path) -> dict[str, Any]:
    """Load CNN metrics, raising a friendly error if the file is absent."""
    metrics_path = Path(path)
    if not metrics_path.is_file():
        raise FileNotFoundError(
            f"Metrics file not found: {metrics_path}. Run `{TRAINING_COMMAND}`."
        )
    with metrics_path.open("r", encoding="utf-8") as metrics_file:
        metrics = json.load(metrics_file)
    if not isinstance(metrics, dict):
        raise ValueError(f"Metrics file must contain a JSON object: {metrics_path}")
    return metrics


def _per_class_data(run_entry: dict[str, Any]) -> dict[str, Any]:
    test_metrics = run_entry.get("test", run_entry)
    per_class = test_metrics.get("per_class")
    if not isinstance(per_class, dict):
        raise ValueError("Run entry must contain a per_class metrics object.")
    missing = [class_name for class_name in CLASSES if class_name not in per_class]
    if missing:
        raise ValueError(f"per_class metrics are missing classes: {', '.join(missing)}.")
    return per_class


def runs_dataframe(metrics: dict[str, Any]) -> pd.DataFrame:
    """Flatten each run into test metrics and per-class sensitivity/precision."""
    rows = []
    for run in metrics.get("runs", []):
        test = run["test"]
        row = {
            "variant": run["variant"],
            "seed": run["seed"],
            "val_f1": run["val_f1"],
            "macro_f1": test["macro_f1"],
            "macro_f1_nsvf": test["macro_f1_nsvf"],
            "accuracy": test["accuracy"],
        }
        for class_name, values in _per_class_data(run).items():
            row[f"{class_name}_sensitivity"] = values["sensitivity"]
            row[f"{class_name}_precision"] = values["precision"]
        rows.append(row)
    return pd.DataFrame(rows)


def summarise_by_variant(df: pd.DataFrame) -> pd.DataFrame:
    """Return mean and sample standard deviation of main metrics per variant."""
    columns = ["val_f1", *METRIC_NAMES]
    missing = [column for column in ["variant", "seed", *columns] if column not in df]
    if missing:
        raise ValueError(f"Run dataframe is missing columns: {', '.join(missing)}.")
    summary = df.groupby("variant", sort=False)[columns].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    return summary.reset_index()


def per_class_table(run_entry: dict[str, Any]) -> pd.DataFrame:
    """Return per-class test sensitivity, precision, F1, and support."""
    per_class = _per_class_data(run_entry)
    rows = [
        {
            "class": class_name,
            "sensitivity": per_class[class_name]["sensitivity"],
            "precision": per_class[class_name]["precision"],
            "f1": per_class[class_name]["f1"],
            "beats": per_class[class_name]["beats"],
        }
        for class_name in CLASSES
    ]
    return pd.DataFrame(rows).set_index("class").loc[CLASSES]


def confusion_array(run_entry: dict[str, Any]) -> np.ndarray:
    """Return the saved 5x5 confusion counts in N, S, V, F, Q order."""
    test_metrics = run_entry.get("test", run_entry)
    confusion = np.asarray(test_metrics["confusion"], dtype=np.int64)
    if confusion.shape != (len(CLASSES), len(CLASSES)):
        raise ValueError(
            f"Confusion matrix must have shape (5, 5), got {confusion.shape}."
        )
    if np.any(confusion < 0):
        raise ValueError("Confusion matrix counts cannot be negative.")
    return confusion


def normalise_rows(cm: np.ndarray) -> np.ndarray:
    """Normalize each confusion-matrix row, leaving empty rows as zeros."""
    counts = np.asarray(cm, dtype=np.float64)
    if counts.ndim != 2 or counts.shape[1] != len(CLASSES):
        raise ValueError("Confusion matrix must be two-dimensional with five columns.")
    row_sums = counts.sum(axis=1, keepdims=True)
    return np.divide(counts, row_sums, out=np.zeros_like(counts), where=row_sums != 0)


def low_support_classes(
    run_entry: dict[str, Any],
    min_beats: int = 30,
) -> list[str]:
    """Return classes with fewer than min_beats recorded test beats."""
    if min_beats < 0:
        raise ValueError("min_beats must be zero or greater.")
    per_class = _per_class_data(run_entry)
    return [
        class_name
        for class_name in CLASSES
        if int(per_class[class_name]["beats"]) < min_beats
    ]


def load_classical_results(
    path: str | Path = "models/classical_metrics.json",
) -> pd.DataFrame | None:
    """Load classical results as a DataFrame, or return None if absent.

    Expected JSON schema: a list of entries, each with ``name``, ``macro_f1``,
    ``macro_f1_nsvf``, ``accuracy``, and ``per_class``. ``per_class`` maps each
    AAMI class name to an object containing ``sensitivity`` and ``precision``.
    The keys in ``CLASSICAL_EXTRAS`` are optional and copied when present. Invalid or unknown schemas raise
    ``ValueError`` rather than being silently interpreted.
    """
    results_path = Path(path)
    if not results_path.is_file():
        return None
    with results_path.open("r", encoding="utf-8") as results_file:
        entries = json.load(results_file)
    if not isinstance(entries, list):
        raise ValueError("Classical metrics must be a JSON list of result entries.")

    rows = []
    required = ("name", *METRIC_NAMES, "per_class")
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise ValueError(f"Classical result entry {index} must be a JSON object.")
        missing = [key for key in required if key not in entry]
        if missing:
            raise ValueError(
                f"Classical result entry {index} is missing: {', '.join(missing)}."
            )
        per_class = entry["per_class"]
        if not isinstance(per_class, dict):
            raise ValueError(f"Classical result entry {index} per_class must be an object.")
        row = {key: entry[key] for key in required if key != "per_class"}
        row.update({key: entry[key] for key in CLASSICAL_EXTRAS if key in entry})
        for class_name in CLASSES:
            class_metrics = per_class.get(class_name)
            if not isinstance(class_metrics, dict):
                raise ValueError(
                    f"Classical result entry {index} is missing per_class.{class_name}."
                )
            for metric in ("sensitivity", "precision"):
                if metric not in class_metrics:
                    raise ValueError(
                        f"Classical result entry {index} is missing "
                        f"per_class.{class_name}.{metric}."
                    )
                row[f"{class_name}_{metric}"] = class_metrics[metric]
        rows.append(row)
    return pd.DataFrame(rows)


def load_classical_entries(path: str | Path) -> list[dict[str, Any]]:
    """Return the raw classical entries that include a confusion matrix."""
    if load_classical_results(path) is None:
        return []
    entries = json.loads(Path(path).read_text(encoding="utf-8"))
    return [entry for entry in entries if "confusion" in entry]


def load_per_patient(path: str | Path) -> dict[str, pd.DataFrame] | None:
    """Return one table per model with a row per test record, or None if absent."""
    if not Path(path).is_file():
        return None
    tables = {}
    for model, rows in json.loads(Path(path).read_text(encoding="utf-8")).items():
        tables[model] = pd.DataFrame(
            [
                {
                    "record": row["record"],
                    "beats": row["beats"],
                    "macro_f1_present": row["macro_f1_present"],
                    "accuracy": row["accuracy"],
                    **{f"{name}_beats": row["counts"][name] for name in CLASSES},
                    **{f"{name}_sensitivity": row["sensitivity"][name] for name in CLASSES},
                }
                for row in rows
            ]
        ).astype({f"{name}_sensitivity": float for name in CLASSES})
    return tables


def load_robustness(path: str | Path) -> pd.DataFrame | None:
    """Return simulated noise and signal-loss runs as a flat table, or None if absent."""
    if not Path(path).is_file():
        return None
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    return pd.DataFrame(
        [
            {
                **{key: value for key, value in row.items() if key != "sensitivity"},
                **{f"{name}_sensitivity": row["sensitivity"][name] for name in CLASSES},
            }
            for row in rows
        ]
    )


def robustness_curve(
    runs: pd.DataFrame,
    test: str,
    metric: str = "macro_f1",
    fill: str | None = None,
) -> pd.DataFrame:
    """Mean and standard deviation of a metric per model and level, over the seeds."""
    chosen = runs[runs["test"] == test]
    if fill is not None:
        chosen = chosen[chosen["fill"] == fill]
    if chosen.empty:
        raise ValueError(f"No {test!r} runs with fill {fill!r}.")
    return (
        chosen.groupby(["model", "level"], sort=False)[metric].agg(["mean", "std"]).reset_index()
    )
