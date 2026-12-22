import numpy as np
import pytest

from app.lib.alerts import (
    AlertConfig,
    evaluate_alerts,
    heart_rate_bpm,
    summarise_alerts,
)


def test_heart_rate_uses_pre_rr_seconds_from_feature_matrix():
    rr_features = np.array(
        [
            [1.0, 20.0, 0.5, 3.0],
            [0.5, 40.0, 1.5, 0.25],
        ]
    )

    rates = heart_rate_bpm(rr_features, fs=360)

    assert rates.tolist() == [60.0, 120.0]
    assert len(rates) == len(rr_features)


def test_heart_rate_converts_one_dimensional_sample_intervals():
    assert heart_rate_bpm(np.array([360]), fs=360).tolist() == [60.0]


@pytest.mark.parametrize("interval", [0.0, -0.5, np.nan, np.inf, -np.inf])
def test_heart_rate_rejects_invalid_rr_intervals(interval):
    with pytest.raises(ValueError, match="finite and greater than zero"):
        heart_rate_bpm(np.array([interval]), fs=360)


def test_ventricular_count_below_threshold_does_not_alert():
    alerts = evaluate_alerts(["N", "V", "V"], [80, 80, 80])

    assert alerts == []


def test_ventricular_threshold_alerts_at_the_beat_that_reaches_it():
    alerts = evaluate_alerts(["N", "V", "V", "V"], [80, 80, 80, 80])

    assert len(alerts) == 1
    assert alerts[0]["beat_index"] == 3
    assert alerts[0]["level"] == "warning"
    assert alerts[0]["rule"] == "ventricular_beats"
    assert alerts[0]["ventricular_count"] == 3


def test_ventricular_beats_spread_outside_window_do_not_alert():
    config = AlertConfig(vent_beats_threshold=3, vent_window=3)

    alerts = evaluate_alerts(
        ["V", "N", "V", "N", "V"],
        [80] * 5,
        config=config,
    )

    assert alerts == []


def test_sustained_ventricular_run_emits_only_one_alert():
    alerts = evaluate_alerts(["N", "N"] + ["V"] * 8, [80] * 10)

    assert len(alerts) == 1
    assert alerts[0]["beat_index"] == 4


def test_ventricular_condition_clears_and_can_alert_again():
    classes = ["V"] * 3 + ["N"] * 10 + ["V"] * 3

    alerts = evaluate_alerts(classes, [80] * len(classes))

    assert [alert["beat_index"] for alert in alerts] == [2, 15]


def test_high_heart_rate_is_strictly_above_threshold_and_deduplicated():
    assert evaluate_alerts(["N"], [120]) == []

    alerts = evaluate_alerts(["N", "N", "N"], [121, 130, 130])

    assert len(alerts) == 1
    assert alerts[0]["beat_index"] == 0
    assert alerts[0]["rule"] == "high_heart_rate"
    assert alerts[0]["level"] == "warning"


def test_low_heart_rate_is_strictly_below_threshold_and_deduplicated():
    assert evaluate_alerts(["N"], [40]) == []

    alerts = evaluate_alerts(["N", "N", "N"], [39, 30, 30])

    assert len(alerts) == 1
    assert alerts[0]["beat_index"] == 0
    assert alerts[0]["rule"] == "low_heart_rate"


def test_ventricular_warning_escalates_once_when_heart_rate_rises():
    alerts = evaluate_alerts(
        ["N", "N", "N", "V", "V", "V", "V"],
        [80, 80, 80, 80, 80, 80, 121],
    )

    assert [(alert["level"], alert["beat_index"]) for alert in alerts] == [
        ("warning", 5),
        ("critical", 6),
    ]
    assert alerts[1]["rule"] == "ventricular_beats_and_high_heart_rate"


def test_ventricular_and_high_hr_starting_together_emit_only_critical():
    alerts = evaluate_alerts(
        ["N", "V", "V", "V"],
        [80, 80, 80, 121],
    )

    assert len(alerts) == 1
    assert alerts[0]["level"] == "critical"
    assert alerts[0]["beat_index"] == 3


def test_custom_config_changes_ventricular_and_high_hr_thresholds():
    config = AlertConfig(
        vent_beats_threshold=2,
        vent_window=5,
        hr_threshold_bpm=100,
    )

    ventricular_alerts = evaluate_alerts(
        ["V", "N", "N", "N", "V"],
        [80] * 5,
        config=config,
    )
    outside_window = evaluate_alerts(
        ["V", "N", "N", "N", "N", "V"],
        [80] * 6,
        config=config,
    )
    heart_rate_alerts = evaluate_alerts(["N"], [101], config=config)

    assert [(alert["beat_index"], alert["rule"]) for alert in ventricular_alerts] == [
        (4, "ventricular_beats")
    ]
    assert outside_window == []
    assert heart_rate_alerts[0]["rule"] == "high_heart_rate"


def test_min_confidence_filters_ventricular_count_but_zero_disables_filter():
    classes = ["V", "V", "V"]
    rates = [80, 80, 80]
    confidences = [0.2, 0.2, 0.2]

    filtered = evaluate_alerts(
        classes,
        rates,
        confidences,
        AlertConfig(min_confidence=0.5),
    )
    unfiltered = evaluate_alerts(
        classes,
        rates,
        confidences,
        AlertConfig(min_confidence=0.0),
    )

    assert filtered == []
    assert len(unfiltered) == 1


def test_alerts_accept_class_names_and_integer_indices():
    named = evaluate_alerts(["V", "V", "V"], [80, 80, 80])
    indexed = evaluate_alerts([2, 2, 2], [80, 80, 80])

    assert [alert["rule"] for alert in named] == ["ventricular_beats"]
    assert [alert["rule"] for alert in indexed] == ["ventricular_beats"]


def test_every_alert_has_required_fields_and_nonclinical_message():
    alerts = []
    alerts.extend(evaluate_alerts(["N", "N"], [121, 121]))
    alerts.extend(evaluate_alerts(["V", "V", "V"], [80, 80, 80]))
    alerts.extend(evaluate_alerts(["V", "V", "V"], [80, 80, 121]))
    alerts.extend(evaluate_alerts(["N", "N"], [39, 39]))
    required_keys = {"beat_index", "level", "rule", "message"}

    assert alerts
    for alert in alerts:
        assert required_keys <= alert.keys()
        assert alert["level"] in {"info", "warning", "critical"}
        assert "illustrative" in alert["message"].lower()
        assert "non-clinical" in alert["message"].lower()


def test_summarise_alerts_counts_all_levels_and_empty_input():
    assert summarise_alerts([]) == {"info": 0, "warning": 0, "critical": 0}
    alerts = [
        {"level": "info"},
        {"level": "warning"},
        {"level": "warning"},
        {"level": "critical"},
    ]

    assert summarise_alerts(alerts) == {"info": 1, "warning": 2, "critical": 1}


def test_empty_alert_inputs_return_empty_list():
    assert evaluate_alerts([], [], []) == []


@pytest.mark.parametrize(
    ("predictions", "rates", "confidences"),
    [
        (["N", "V"], [80], None),
        (["N", "V"], [80, 80], [0.9]),
    ],
)
def test_mismatched_alert_input_lengths_raise_value_error(predictions, rates, confidences):
    with pytest.raises(ValueError, match="match"):
        evaluate_alerts(predictions, rates, confidences)
