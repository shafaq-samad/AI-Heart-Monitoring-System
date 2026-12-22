from pathlib import Path

from streamlit.testing.v1 import AppTest


APP_PATH = Path(__file__).parents[1] / "app" / "app.py"
DEFAULT_VALUES = (3, 10, 120.0, 40.0, 0.0)


def _config_values(config):
    return (
        config.vent_beats_threshold,
        config.vent_window,
        config.hr_threshold_bpm,
        config.low_hr_threshold_bpm,
        config.min_confidence,
    )


def test_alert_settings_save_validation_and_reset():
    app = AppTest.from_file(str(APP_PATH)).run(timeout=90)
    assert not app.exception
    app.switch_page("pages_src/alert_settings.py").run(timeout=90)

    assert not app.exception
    assert _config_values(app.session_state["alert_config"]) == DEFAULT_VALUES
    assert any("not medical guidance" in item.value for item in app.markdown)
    default_demo = app.dataframe[-1].value.copy()

    app.number_input(key="alert_settings_vent_beats_threshold").set_value(11)
    app.form_submit_button[0].click().run(timeout=90)
    assert not app.exception
    assert _config_values(app.session_state["alert_config"]) == DEFAULT_VALUES
    assert any(
        "must not exceed the ventricular window" in item.value
        for item in app.error
    )

    app.number_input(key="alert_settings_vent_beats_threshold").set_value(3)
    app.number_input(key="alert_settings_low_hr_threshold_bpm").set_value(120.0)
    app.form_submit_button[0].click().run(timeout=90)
    assert not app.exception
    assert _config_values(app.session_state["alert_config"]) == DEFAULT_VALUES
    assert any(
        "must be below the high heart-rate threshold" in item.value
        for item in app.error
    )

    app.number_input(key="alert_settings_low_hr_threshold_bpm").set_value(40.0)
    app.number_input(key="alert_settings_vent_beats_threshold").set_value(4)
    app.number_input(key="alert_settings_hr_threshold_bpm").set_value(110.0)
    app.form_submit_button[0].click().run(timeout=90)
    assert not app.exception
    saved_config = app.session_state["alert_config"]
    assert type(saved_config).__name__ == "AlertConfig"
    assert _config_values(saved_config) == (4, 10, 110.0, 40.0, 0.0)
    assert not default_demo.equals(app.dataframe[-1].value)

    reset_button = next(
        button for button in app.button if button.label == "Reset to defaults"
    )
    reset_button.click().run(timeout=90)
    assert not app.exception
    assert _config_values(app.session_state["alert_config"]) == DEFAULT_VALUES
    assert default_demo.equals(app.dataframe[-1].value)
