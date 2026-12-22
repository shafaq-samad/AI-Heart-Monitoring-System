"""Streamlit entry point and page navigation."""
from pathlib import Path

import streamlit as st


PAGES_DIR = Path(__file__).parent / "pages_src"

pages = [
    st.Page(PAGES_DIR / "patient_monitor.py", title="Patient Monitor", default=True),
    st.Page(PAGES_DIR / "data_exploration.py", title="Data Exploration"),
    st.Page(PAGES_DIR / "evaluation_comparison.py", title="Evaluation and Comparison"),
    st.Page(PAGES_DIR / "csv_upload.py", title="CSV Upload"),
    st.Page(PAGES_DIR / "alert_settings.py", title="Alert Settings"),
]

st.set_page_config(page_title="Heartbeat Classification", page_icon=":material/ecg_heart:", layout="wide")
page = st.navigation(pages)
page.run()
