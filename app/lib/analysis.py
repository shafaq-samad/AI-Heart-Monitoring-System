"""Pure analysis orchestration for validated ECG uploads."""

import numpy as np

from src.config import FS
from src.labels import CLASSES

from .alerts import AlertConfig, evaluate_alerts, heart_rate_bpm, summarise_alerts
from .csv_io import ValidationResult, results_to_dataframe
from .predict import predict_beats


def analyse_upload(
    validation: ValidationResult,
    alert_config: AlertConfig | None = None,
) -> dict | None:
    """Predict an accepted upload and summarize its heart rates and alerts."""
    if not validation.ok:
        return None

    prediction = predict_beats(validation.X, validation.rr)
    count = len(validation.X)
    errors = []
    alerts = []
    alert_summary = summarise_alerts(alerts)
    hr_bpm = None
    hr_stats = {"min": None, "mean": None, "max": None}

    try:
        hr_bpm = heart_rate_bpm(validation.rr, FS)
        hr_stats = {
            "min": float(np.min(hr_bpm)),
            "mean": float(np.mean(hr_bpm)),
            "max": float(np.max(hr_bpm)),
        }
    except ValueError as error:
        errors.append(f"Heart rate could not be calculated: {error}")

    if hr_bpm is not None:
        try:
            alerts = evaluate_alerts(
                prediction["predicted_class"],
                hr_bpm,
                prediction["confidence"],
                alert_config,
            )
            alert_summary = summarise_alerts(alerts)
        except ValueError as error:
            errors.append(f"Alerts could not be calculated: {error}")

    results_hr_bpm = (
        hr_bpm if hr_bpm is not None else np.full(count, np.nan, dtype=np.float64)
    )
    results_df = results_to_dataframe(
        validation,
        prediction["probabilities"],
        prediction["predicted_class"],
        prediction["confidence"],
        results_hr_bpm,
    )
    class_counts = {
        class_name: int(np.count_nonzero(prediction["predicted_class"] == class_name))
        for class_name in CLASSES
    }

    accuracy_vs_labels = None
    confusion = None
    if validation.labels is not None:
        class_indices = {class_name: index for index, class_name in enumerate(CLASSES)}
        recorded_indices = np.asarray(
            [class_indices[label] for label in validation.labels],
            dtype=np.int64,
        )
        predicted_indices = np.asarray(prediction["predicted_index"], dtype=np.int64)
        confusion = np.zeros((len(CLASSES), len(CLASSES)), dtype=np.int64)
        np.add.at(confusion, (recorded_indices, predicted_indices), 1)
        accuracy_vs_labels = float(np.mean(recorded_indices == predicted_indices))

    return {
        "probabilities": prediction["probabilities"],
        "predicted_class": prediction["predicted_class"],
        "predicted_index": prediction["predicted_index"],
        "confidence": prediction["confidence"],
        "hr_bpm": hr_bpm,
        "hr_stats": hr_stats,
        "alerts": alerts,
        "alert_summary": alert_summary,
        "class_counts": class_counts,
        "results_df": results_df,
        "accuracy_vs_labels": accuracy_vs_labels,
        "confusion": confusion,
        "errors": errors,
    }
