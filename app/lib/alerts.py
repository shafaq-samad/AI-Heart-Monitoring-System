"""Illustrative heartbeat alerts. This module has no Streamlit dependency."""
from dataclasses import dataclass

import numpy as np

from src.labels import CLASSES


@dataclass(frozen=True)
class AlertConfig:
    vent_beats_threshold: int = 3
    vent_window: int = 10
    hr_threshold_bpm: float = 120.0
    low_hr_threshold_bpm: float = 40.0
    min_confidence: float = 0.0

    def __post_init__(self) -> None:
        if self.vent_beats_threshold < 1:
            raise ValueError("vent_beats_threshold must be at least 1.")
        if self.vent_window < 1:
            raise ValueError("vent_window must be at least 1.")
        if self.hr_threshold_bpm <= 0 or self.low_hr_threshold_bpm < 0:
            raise ValueError("Heart-rate thresholds must be non-negative, with a positive high threshold.")
        if not 0 <= self.min_confidence <= 1:
            raise ValueError("min_confidence must be between 0 and 1.")


def heart_rate_bpm(rr_features_or_intervals: np.ndarray, fs: float) -> np.ndarray:
    """Convert pre-RR features (seconds) or one-dimensional RR samples to BPM.

    A feature matrix uses its first column, ``pre_rr``, which is already in
    seconds. A one-dimensional RR interval array is interpreted as sample counts.
    """
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError(f"fs must be a positive finite sampling rate, got {fs}.")
    values = np.asarray(rr_features_or_intervals, dtype=np.float64)
    if values.ndim == 1:
        intervals_seconds = values / fs
    elif values.ndim == 2 and values.shape[1] == 4:
        intervals_seconds = values[:, 0]
    else:
        raise ValueError(
            "RR input must be a one-dimensional array of sample intervals "
            f"or a feature matrix with shape (n, 4), got {values.shape}."
        )
    if not np.isfinite(intervals_seconds).all() or np.any(intervals_seconds <= 0):
        raise ValueError("RR intervals must be finite and greater than zero.")
    return 60.0 / intervals_seconds


def _class_is_ventricular(value: object) -> bool:
    if isinstance(value, (str, np.str_)):
        if value not in CLASSES:
            raise ValueError(f"Unknown predicted class {value!r}.")
        return value == "V"
    if isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)):
        if value < 0 or value >= len(CLASSES):
            raise ValueError(f"Predicted class index {value} is outside 0..{len(CLASSES) - 1}.")
        return int(value) == CLASSES.index("V")
    raise TypeError(f"Predicted classes must be AAMI names or integer indices, got {value!r}.")


def _alert(
    beat_index: int,
    level: str,
    rule: str,
    message: str,
    ventricular_count: int | None = None,
    heart_rate: float | None = None,
) -> dict:
    result = {
        "beat_index": beat_index,
        "level": level,
        "rule": rule,
        "message": f"{message} These are illustrative, non-clinical thresholds.",
    }
    if ventricular_count is not None:
        result["ventricular_count"] = ventricular_count
    if heart_rate is not None:
        result["heart_rate_bpm"] = float(heart_rate)
    return result


def evaluate_alerts(
    pred_classes: np.ndarray,
    hr_bpm: np.ndarray,
    confidences: np.ndarray | None = None,
    config: AlertConfig | None = None,
) -> list[dict]:
    """Emit alerts when a rule activates, and when ventricular/high-HR escalates."""
    config = config or AlertConfig()
    predictions = np.asarray(pred_classes)
    rates = np.asarray(hr_bpm, dtype=np.float64)
    if predictions.ndim != 1:
        raise ValueError(f"pred_classes must be one-dimensional, got {predictions.shape}.")
    if rates.ndim != 1 or len(rates) != len(predictions):
        raise ValueError("hr_bpm must be one-dimensional and match pred_classes.")
    if not np.isfinite(rates).all():
        raise ValueError("hr_bpm must contain only finite values.")
    if confidences is None:
        if config.min_confidence > 0:
            raise ValueError("confidences are required when min_confidence is enabled.")
        confidence_values = np.ones(len(predictions), dtype=np.float64)
    else:
        confidence_values = np.asarray(confidences, dtype=np.float64)
        if confidence_values.ndim != 1 or len(confidence_values) != len(predictions):
            raise ValueError("confidences must be one-dimensional and match pred_classes.")
        if (
            not np.isfinite(confidence_values).all()
            or np.any(confidence_values < 0)
            or np.any(confidence_values > 1)
        ):
            raise ValueError("confidences must be finite values between 0 and 1.")

    ventricular = np.array([_class_is_ventricular(value) for value in predictions])
    if config.min_confidence > 0:
        ventricular &= confidence_values >= config.min_confidence

    alerts = []
    previous_ventricular = False
    previous_high_hr = False
    previous_low_hr = False
    previous_combined = False
    for beat_index, rate in enumerate(rates):
        start = max(0, beat_index - config.vent_window + 1)
        ventricular_count = int(ventricular[start : beat_index + 1].sum())
        ventricular_active = ventricular_count >= config.vent_beats_threshold
        high_hr_active = rate > config.hr_threshold_bpm
        low_hr_active = rate < config.low_hr_threshold_bpm
        combined_active = ventricular_active and high_hr_active

        if combined_active and not previous_combined:
            alerts.append(
                _alert(
                    beat_index,
                    "critical",
                    "ventricular_beats_and_high_heart_rate",
                    f"{ventricular_count} ventricular predictions in the last "
                    f"{min(config.vent_window, beat_index + 1)} beats and heart rate "
                    f"{rate:.1f} bpm exceed the illustrative thresholds.",
                    ventricular_count,
                    rate,
                )
            )
        elif not combined_active:
            if ventricular_active and not previous_ventricular:
                alerts.append(
                    _alert(
                        beat_index,
                        "warning",
                        "ventricular_beats",
                        f"{ventricular_count} ventricular predictions in the last "
                        f"{min(config.vent_window, beat_index + 1)} beats meet the "
                        f"illustrative threshold of {config.vent_beats_threshold}.",
                        ventricular_count,
                    )
                )
            if high_hr_active and not previous_high_hr:
                alerts.append(
                    _alert(
                        beat_index,
                        "warning",
                        "high_heart_rate",
                        f"Heart rate is {rate:.1f} bpm, above the illustrative "
                        f"threshold of {config.hr_threshold_bpm:.1f} bpm.",
                        heart_rate=rate,
                    )
                )

        if low_hr_active and not previous_low_hr:
            alerts.append(
                _alert(
                    beat_index,
                    "warning",
                    "low_heart_rate",
                    f"Heart rate is {rate:.1f} bpm, below the illustrative "
                    f"threshold of {config.low_hr_threshold_bpm:.1f} bpm.",
                    heart_rate=rate,
                )
            )

        previous_ventricular = ventricular_active
        previous_high_hr = high_hr_active
        previous_low_hr = low_hr_active
        previous_combined = combined_active
    return alerts


def summarise_alerts(alerts: list[dict]) -> dict[str, int]:
    """Return alert counts for each supported severity."""
    summary = {"info": 0, "warning": 0, "critical": 0}
    for alert in alerts:
        level = alert["level"]
        if level not in summary:
            raise ValueError(f"Unsupported alert level {level!r}.")
        summary[level] += 1
    return summary
