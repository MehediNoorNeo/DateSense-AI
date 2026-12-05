"""DateSense AI — Main Streamlit application entrypoint."""

import streamlit as st

from components.sidebar import render_sidebar
from components.styles import inject_custom_css
from utils.constants import APP_NAME, LOGO_PATH
from utils.helpers import init_session_state


st.set_page_config(
    page_title=f"{APP_NAME} | Date Fruit Classification & Research",
    page_icon=str(LOGO_PATH) if LOGO_PATH.exists() else None,
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_custom_css()
init_session_state()

pages = [
    st.Page("pages/1_Overview.py", title="Overview Dashboard", default=True),
    st.Page("pages/2_Single_Classification.py", title="Single Classification"),
    st.Page("pages/3_Batch_Classification.py", title="Batch Classification"),
    st.Page("pages/4_Dataset_Analytics.py", title="Dataset Analytics"),
    st.Page("pages/5_Model_Performance.py", title="Model Performance"),
    st.Page("pages/6_Prediction_History.py", title="Prediction History"),
    st.Page("pages/7_About.py", title="About DateSense AI"),
]

current_page = st.navigation(pages, position="hidden")
render_sidebar()
current_page.run()
