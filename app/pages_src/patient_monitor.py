import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from lib.alerts import AlertConfig, evaluate_alerts, heart_rate_bpm
from lib.model_io import CLASSES, get_split_indices, load_beats
from lib.predict import predict_beats
from theme import chart_colors, render_disclaimer, style_chart
from src.config import FS

PLAIN_LABELS = {
    "N": "Normal",
    "S": "Supraventricular",
    "V": "Ventricular",
    "F": "Fusion",
    "Q": "Unknown/Other",
}
RECORD_KEY = "patient_monitor_record_id"
POSITION_KEY = "patient_monitor_position"


@st.cache_data(show_spinner="Predicting beats for this record...")
def _predict_record(record_id: int) -> dict:
    X, y, rr, records = load_beats()
    test_indices = get_split_indices(records)["test"]
    record_indices = test_indices[records[test_indices] == record_id]
    if not len(record_indices):
        raise ValueError(f"Record {record_id} has no beats in the test split.")

    prediction = predict_beats(X[record_indices], rr[record_indices])
    return {
        "X": X[record_indices],
        "y": y[record_indices],
        "rr": rr[record_indices],
        "prediction": prediction,
    }


def _plot_waveform(
    signals: np.ndarray,
    current_index: int,
    window_size: int,
) -> plt.Figure:
    sample_times = (np.arange(signals.shape[1]) - 100) / FS
    start_index = max(0, current_index - window_size + 1)
    colors = chart_colors()
    figure, axis = plt.subplots(figsize=(9, 3.8))

    prior_label_used = False
    for beat_index in range(start_index, current_index):
        axis.plot(
            sample_times,
            signals[beat_index],
            color=colors["muted"],
            linewidth=0.9,
            alpha=0.25,
            label=None if prior_label_used else "Earlier beats in window",
        )
        prior_label_used = True

    axis.plot(
        sample_times,
        signals[current_index],
        color=colors["primary"],
        linewidth=1.8,
        label="Selected beat",
    )
    axis.axvline(0, color=colors["muted"], linestyle="--", linewidth=1)
    axis.set_xlabel("Time from R peak (seconds)")
    axis.set_ylabel("Normalized ECG amplitude")
    axis.set_title("Beat waveform")
    axis.legend(frameon=False, loc="upper right")
    figure.tight_layout()
    style_chart(figure)
    return figure


def _plot_probabilities(probabilities: np.ndarray) -> plt.Figure:
    colors = chart_colors()
    figure, axis = plt.subplots(figsize=(6, 3.8))
    bars = axis.bar(CLASSES, probabilities, color=colors["series"])
    axis.set_ylim(0, 1.12)  # room for the label above a full bar
    axis.set_yticks(np.linspace(0, 1, 6))
    axis.set_ylabel("Probability")
    axis.set_title("Class probabilities")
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


def _active_alert_at(
    prediction: dict,
    heart_rates: np.ndarray,
    current_index: int,
    config: AlertConfig,
) -> dict | None:
    start_index = max(0, current_index - config.vent_window + 1)
    current_window_classes = prediction["predicted_class"][start_index : current_index + 1]
    current_window_confidence = prediction["confidence"][start_index : current_index + 1]
    current_rate = heart_rates[current_index]
    current_window_rates = np.full(len(current_window_classes), current_rate)
    active_events = evaluate_alerts(
        current_window_classes,
        current_window_rates,
        current_window_confidence,
        config,
    )
    priority = (
        "ventricular_beats_and_high_heart_rate",
        "ventricular_beats",
        "high_heart_rate",
        "low_heart_rate",
    )
    for rule in priority:
        for alert in reversed(active_events):
            if alert["rule"] == rule:
                return alert
    return None


def _move(step: int, beat_count: int) -> None:
    """Runs before the page redraws, so quick clicks are not lost."""
    position = int(st.session_state.get(POSITION_KEY, 1)) + step
    st.session_state[POSITION_KEY] = min(max(position, 1), beat_count)


render_disclaimer()
st.title("Patient Monitor")

X, y, rr, record_ids = load_beats()
split_indices = get_split_indices(record_ids)
test_indices = split_indices["test"]
test_record_ids = np.unique(record_ids[test_indices]).astype(int).tolist()

if not test_record_ids:
    st.info("No records are available in the test split.")
    st.stop()

ventricular_index = CLASSES.index("V")
test_ventricular_record_ids, test_ventricular_counts = np.unique(
    record_ids[test_indices][y[test_indices] == ventricular_index],
    return_counts=True,
)
ventricular_count_by_record = dict(
    zip(test_ventricular_record_ids.astype(int), test_ventricular_counts)
)
default_record_id = max(
    test_record_ids,
    key=lambda record_id: ventricular_count_by_record.get(record_id, 0),
)

if st.session_state.get(RECORD_KEY) not in test_record_ids:
    st.session_state[RECORD_KEY] = default_record_id

record_id = st.selectbox(
    "Test record",
    options=test_record_ids,
    format_func=lambda value: f"Record {value}",
    key=RECORD_KEY,
)
st.caption("Replays recorded MIT-BIH beats. This is not live monitoring.")

previous_record_id = st.session_state.get("_patient_monitor_previous_record_id")
if previous_record_id != record_id:
    st.session_state["_patient_monitor_previous_record_id"] = record_id
    st.session_state[POSITION_KEY] = 1

window_size = st.slider(
    "Window size (beats shown at once)",
    min_value=5,
    max_value=30,
    value=10,
    step=1,
    key="patient_monitor_window_size",
)

record_data = _predict_record(record_id)
record_X = record_data["X"]
record_y = record_data["y"]
record_rr = record_data["rr"]
prediction = record_data["prediction"]
beat_count = len(record_X)

position = min(max(int(st.session_state.get(POSITION_KEY, 1)), 1), beat_count)
# Writing the same value again would overwrite a slider move that is still on its way
if st.session_state.get(POSITION_KEY) != position:
    st.session_state[POSITION_KEY] = position
previous_column, slider_column, next_column = st.columns([1.5, 6, 1.5])
with previous_column:
    st.button(
        "Previous beat",
        disabled=position <= 1,
        use_container_width=True,
        key="patient_monitor_previous",
        on_click=_move,
        args=(-1, beat_count),
    )
with next_column:
    st.button(
        "Next beat",
        disabled=position >= beat_count,
        use_container_width=True,
        key="patient_monitor_next",
        on_click=_move,
        args=(1, beat_count),
    )

with slider_column:
    position = st.slider(
        "Beat position",
        min_value=1,
        max_value=beat_count,
        step=1,
        key=POSITION_KEY,
    )
current_index = position - 1

predicted_class = str(prediction["predicted_class"][current_index])
predicted_name = PLAIN_LABELS[predicted_class]
confidence = float(prediction["confidence"][current_index])
recorded_class = CLASSES[int(record_y[current_index])]
recorded_name = PLAIN_LABELS[recorded_class]
mismatch = predicted_class != recorded_class

prediction_column, confidence_column, annotation_column = st.columns(3)
prediction_column.metric("Predicted class", predicted_name)
prediction_column.caption(f"AAMI class {predicted_class}")
confidence_column.metric("Confidence", f"{confidence:.1%}")
annotation_column.metric("Recorded annotation", recorded_name)
annotation_column.caption(f"Recorded AAMI class {recorded_class}")

with st.container(border=True):
    if mismatch:
        st.markdown(
            f"**Mismatch:** predicted {predicted_name} ({predicted_class}), "
            f"recorded annotation {recorded_name} ({recorded_class})."
        )
    else:
        st.markdown("**Match:** prediction agrees with the recorded annotation.")

waveform_column, probability_column = st.columns([1.4, 1])
with waveform_column:
    st.caption(f"Beat {position} of {beat_count}")
    waveform_figure = _plot_waveform(record_X, current_index, window_size)
    st.pyplot(waveform_figure, clear_figure=True)
    plt.close(waveform_figure)
with probability_column:
    probability_figure = _plot_probabilities(
        prediction["probabilities"][current_index]
    )
    st.pyplot(probability_figure, clear_figure=True)
    plt.close(probability_figure)

alert_config = st.session_state.get("alert_config", AlertConfig())
heart_rates = None
record_alerts = None
active_alert = None
try:
    if isinstance(alert_config, dict):
        alert_config = AlertConfig(**alert_config)
    if not isinstance(alert_config, AlertConfig):
        raise TypeError("alert_config must be an AlertConfig or a dictionary of its values.")
    heart_rates = heart_rate_bpm(record_rr, FS)
    record_alerts = evaluate_alerts(
        prediction["predicted_class"],
        heart_rates,
        prediction["confidence"],
        alert_config,
    )
    active_alert = _active_alert_at(
        prediction,
        heart_rates,
        current_index,
        alert_config,
    )
except (TypeError, ValueError, OverflowError) as error:
    st.error(f"Heart rate and alerts could not be calculated: {error}")

if heart_rates is not None:
    st.subheader("Heart rate")
    heart_rate_columns = st.columns(4)
    heart_rate_columns[0].metric(
        "Current",
        f"{heart_rates[current_index]:.1f} bpm",
    )
    heart_rate_columns[1].metric("Record minimum", f"{np.min(heart_rates):.1f} bpm")
    heart_rate_columns[2].metric("Record mean", f"{np.mean(heart_rates):.1f} bpm")
    heart_rate_columns[3].metric("Record maximum", f"{np.max(heart_rates):.1f} bpm")

st.subheader("Alerts")
if record_alerts is not None:
    if active_alert is None:
        with st.container(border=True):
            st.markdown("**No active alert at this beat.**")
    else:
        with st.container(border=True):
            st.markdown(f"**Most recent active alert: {active_alert['level'].upper()}**")
            st.write(active_alert["message"])

    visible_alerts = [
        alert for alert in record_alerts if alert["beat_index"] <= current_index
    ]
    if visible_alerts:
        level_labels = {
            "info": "ⓘ INFO",
            "warning": "⚠ WARNING",
            "critical": "‼ CRITICAL",
        }
        alert_rows = [
            {
                "Beat index": alert["beat_index"] + 1,
                "Level": level_labels[alert["level"]],
                "Rule": alert["rule"],
                "Message": alert["message"],
            }
            for alert in visible_alerts
        ]
        st.dataframe(alert_rows, hide_index=True, use_container_width=True)
    else:
        st.caption("No alerts have been triggered up to this beat.")
else:
    st.caption("The alert log is unavailable because its calculation failed.")
