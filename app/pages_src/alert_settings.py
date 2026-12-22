import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from lib.alerts import AlertConfig, evaluate_alerts
from theme import chart_colors, render_disclaimer, style_chart


ALERT_CONFIG_KEY = "alert_config"
FIELD_KEYS = {
    "vent_beats_threshold": "alert_settings_vent_beats_threshold",
    "vent_window": "alert_settings_vent_window",
    "hr_threshold_bpm": "alert_settings_hr_threshold_bpm",
    "low_hr_threshold_bpm": "alert_settings_low_hr_threshold_bpm",
    "min_confidence": "alert_settings_min_confidence",
}
DEMO_CLASSES = np.asarray(
    ["N", "V", "V", "V", "N", "N", "V", "V", "V", "N",
     "N", "V", "V", "V", "N", "N", "N", "V", "V", "V"]
)
DEMO_HEART_RATES = np.asarray(
    [75, 80, 125, 130, 135, 95, 85, 122, 128, 110,
     115, 125, 130, 140, 75, 35, 38, 124, 128, 130],
    dtype=np.float64,
)
DEMO_CONFIDENCES = np.asarray(
    [0.98, 0.96, 0.91, 0.95, 0.99, 0.97, 0.94, 0.92, 0.97, 0.99,
     0.98, 0.95, 0.93, 0.96, 0.99, 0.98, 0.97, 0.94, 0.92, 0.95],
    dtype=np.float64,
)


def _read_active_config() -> AlertConfig:
    configured = st.session_state.get(ALERT_CONFIG_KEY)
    if configured is None:
        configured = AlertConfig()
    elif isinstance(configured, dict):
        try:
            configured = AlertConfig(**configured)
        except (TypeError, ValueError) as error:
            st.error(f"Saved alert settings are invalid: {error}.")
            st.stop()
    elif not isinstance(configured, AlertConfig):
        st.error("Saved alert settings must be an AlertConfig object or a field dictionary.")
        st.stop()
    st.session_state[ALERT_CONFIG_KEY] = configured
    return configured


def _plot_demo_timeline(alerts: list[dict]) -> plt.Figure:
    colors = chart_colors()
    beats = np.arange(1, len(DEMO_CLASSES) + 1)
    figure, axis = plt.subplots(figsize=(10, 4))
    axis.plot(
        beats,
        DEMO_HEART_RATES,
        color=colors["primary"],
        marker=".",
        linewidth=1.5,
        label="Heart rate",
    )

    ventricular_indices = np.flatnonzero(DEMO_CLASSES == "V")
    axis.scatter(
        ventricular_indices + 1,
        DEMO_HEART_RATES[ventricular_indices],
        color=colors["series"][1],
        marker="o",
        s=55,
        label="V prediction",
        zorder=3,
    )

    alert_markers = {
        "info": ("o", colors["series"][4]),
        "warning": ("^", colors["series"][2]),
        "critical": ("X", "#A12622"),
    }
    for level, (marker, color) in alert_markers.items():
        events = [alert for alert in alerts if alert["level"] == level]
        if not events:
            continue
        indices = np.asarray([alert["beat_index"] for alert in events], dtype=int)
        axis.scatter(
            indices + 1,
            DEMO_HEART_RATES[indices] + 3,
            color=color,
            marker=marker,
            s=85,
            label=f"{level.title()} alert",
            zorder=4,
        )

    axis.set_xticks(beats)
    axis.set_xlabel("Beat")
    axis.set_ylabel("Heart rate (bpm)")
    axis.set_title("Fixed 20-beat alert demonstration")
    axis.grid(axis="y", alpha=0.25)
    axis.legend(frameon=False, ncol=2)
    figure.tight_layout()
    style_chart(figure)
    return figure


render_disclaimer()
st.title("Alert Settings")
st.markdown(
    "These thresholds are illustrative and non-clinical. They were chosen for "
    "a student project and are not medical guidance."
)

active_config = _read_active_config()
if st.button("Reset to defaults", key="alert_settings_reset"):
    st.session_state[ALERT_CONFIG_KEY] = AlertConfig()
    for field_name, widget_key in FIELD_KEYS.items():
        st.session_state[widget_key] = getattr(AlertConfig(), field_name)
    st.rerun()

for field_name, widget_key in FIELD_KEYS.items():
    if widget_key not in st.session_state:
        value = getattr(active_config, field_name)
        is_count = field_name in ("vent_beats_threshold", "vent_window")
        st.session_state[widget_key] = int(value) if is_count else float(value)

with st.form("alert_settings_form"):
    ventricular_column, window_column = st.columns(2)
    with ventricular_column:
        vent_beats_threshold = st.number_input(
            "Ventricular beats threshold",
            min_value=1,
            max_value=30,
            step=1,
            key=FIELD_KEYS["vent_beats_threshold"],
            help="Number of ventricular predictions required within the rolling window.",
        )
    with window_column:
        vent_window = st.number_input(
            "Ventricular window (beats)",
            min_value=1,
            max_value=30,
            step=1,
            key=FIELD_KEYS["vent_window"],
            help="Number of most recent beats checked by the ventricular rule.",
        )
    high_hr_column, low_hr_column = st.columns(2)
    with high_hr_column:
        hr_threshold_bpm = st.number_input(
            "High heart-rate threshold (bpm)",
            min_value=1.0,
            max_value=240.0,
            step=1.0,
            key=FIELD_KEYS["hr_threshold_bpm"],
            help="High heart rate means strictly above this value.",
        )
    with low_hr_column:
        low_hr_threshold_bpm = st.number_input(
            "Low heart-rate threshold (bpm)",
            min_value=0.0,
            max_value=240.0,
            step=1.0,
            key=FIELD_KEYS["low_hr_threshold_bpm"],
            help="Low heart rate means strictly below this value.",
        )
    min_confidence = st.number_input(
        "Minimum confidence for ventricular predictions",
        min_value=0.0,
        max_value=1.0,
        step=0.05,
        format="%.2f",
        key=FIELD_KEYS["min_confidence"],
        help="V predictions below this confidence are ignored by ventricular-beat rules.",
    )
    save_settings = st.form_submit_button("Save settings")

if save_settings:
    validation_errors = []
    if vent_beats_threshold > vent_window:
        validation_errors.append(
            "Ventricular beats threshold must not exceed the ventricular window."
        )
    if low_hr_threshold_bpm >= hr_threshold_bpm:
        validation_errors.append(
            "Low heart-rate threshold must be below the high heart-rate threshold."
        )
    if validation_errors:
        for error in validation_errors:
            st.error(error)
    else:
        try:
            saved_config = AlertConfig(
                vent_beats_threshold=int(vent_beats_threshold),
                vent_window=int(vent_window),
                hr_threshold_bpm=float(hr_threshold_bpm),
                low_hr_threshold_bpm=float(low_hr_threshold_bpm),
                min_confidence=float(min_confidence),
            )
        except ValueError as error:
            st.error(f"Alert settings could not be saved: {error}.")
        else:
            st.session_state[ALERT_CONFIG_KEY] = saved_config
            active_config = saved_config
            st.success("Alert settings saved.")

st.subheader("Active values")
st.caption("These are the settings used by the monitor, upload analysis, and demo.")
active_values = pd.DataFrame(
    [
        {"Setting": "Ventricular beats threshold", "Value": active_config.vent_beats_threshold},
        {"Setting": "Ventricular window", "Value": active_config.vent_window},
        {"Setting": "High heart-rate threshold (bpm)", "Value": active_config.hr_threshold_bpm},
        {"Setting": "Low heart-rate threshold (bpm)", "Value": active_config.low_hr_threshold_bpm},
        {"Setting": "Minimum confidence", "Value": active_config.min_confidence},
    ]
)
st.dataframe(active_values, hide_index=True, width="stretch")

st.subheader("What triggers each rule")
st.caption("Alerts are illustrative. A rule logs when it becomes active, not on every beat.")
rules = pd.DataFrame(
    [
        {
            "Rule": "Ventricular beats",
            "Trigger": (
                f"At least {active_config.vent_beats_threshold} qualifying V predictions "
                f"in the last {active_config.vent_window} beats, without the combined "
                "condition."
            ),
            "Level": "Warning",
        },
        {
            "Rule": "High heart rate",
            "Trigger": (
                f"Heart rate is above {active_config.hr_threshold_bpm:.1f} bpm, "
                "without the combined condition."
            ),
            "Level": "Warning",
        },
        {
            "Rule": "Ventricular beats and high heart rate",
            "Trigger": (
                f"Both the ventricular-beat rule and heart rate above "
                f"{active_config.hr_threshold_bpm:.1f} bpm are active."
            ),
            "Level": "Critical",
        },
        {
            "Rule": "Low heart rate",
            "Trigger": f"Heart rate is below {active_config.low_hr_threshold_bpm:.1f} bpm.",
            "Level": "Warning",
        },
    ]
)
st.dataframe(rules, hide_index=True, width="stretch")

st.subheader("Interactive demonstration")
st.caption(
    "A fixed, hand-built sequence of 20 beats is evaluated with the active settings. "
    "Save or reset settings to update the alert log and timeline."
)
demo_alerts = evaluate_alerts(
    DEMO_CLASSES,
    DEMO_HEART_RATES,
    DEMO_CONFIDENCES,
    active_config,
)
if demo_alerts:
    demo_log = pd.DataFrame(
        [
            {
                "Beat": alert["beat_index"] + 1,
                "Level": alert["level"].upper(),
                "Rule": alert["rule"],
                "Message": alert["message"],
            }
            for alert in demo_alerts
        ]
    )
    st.dataframe(demo_log, hide_index=True, width="stretch")
else:
    st.caption("No alerts were triggered by this demonstration sequence.")

timeline = _plot_demo_timeline(demo_alerts)
st.pyplot(timeline, clear_figure=True)
plt.close(timeline)
