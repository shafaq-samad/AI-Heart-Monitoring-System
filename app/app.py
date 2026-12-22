"""Streamlit entry point and page navigation."""
from pathlib import Path

import streamlit as st

from theme import apply_theme, render_sidebar_brand

APP_DIR = Path(__file__).parent
PAGES_DIR = APP_DIR / "pages_src"
ICON = str(APP_DIR / "static" / "icon.png")


def _page(file_name: str, title: str, icon: str, default: bool = False):
    return st.Page(
        PAGES_DIR / file_name, title=title, icon=f":material/{icon}:", default=default
    )


pages = {
    "Monitoring": [
        _page("patient_monitor.py", "Patient Monitor", "ecg_heart", default=True),
        _page("csv_upload.py", "CSV Upload", "upload_file"),
        _page("alert_settings.py", "Alert Settings", "notifications"),
    ],
    "Data and models": [
        _page("data_exploration.py", "Data Exploration", "bar_chart"),
        _page("evaluation_comparison.py", "Evaluation and Comparison", "analytics"),
    ],
}

st.set_page_config(page_title="Heartbeat Classification", page_icon=ICON, layout="wide")
page = st.navigation(pages)
# Loaded here, not in the pages, so the sidebar keeps its style when the page changes
apply_theme()
render_sidebar_brand(ICON)
page.run()
