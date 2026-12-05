"""Sidebar navigation and brand identity component."""

import streamlit as st

from utils.constants import APP_NAME, APP_TAGLINE, LOGO_PATH
from utils.model_loader import get_device
from utils.helpers import init_session_state


NAV_ITEMS = [
    ("pages/1_Overview.py", "Overview Dashboard"),
    ("pages/2_Single_Classification.py", "Single Classification"),
    ("pages/3_Batch_Classification.py", "Batch Classification"),
    ("pages/4_Dataset_Analytics.py", "Dataset Analytics"),
    ("pages/5_Model_Performance.py", "Model Performance"),
    ("pages/6_Prediction_History.py", "Prediction History"),
    ("pages/7_About.py", "About DateSense AI"),
]


def render_sidebar() -> None:
    """Render the persistent DateSense AI navigation sidebar."""
    init_session_state()

    with st.sidebar:
        col_logo, col_title = st.columns([1, 3], vertical_alignment="center")
        with col_logo:
            if LOGO_PATH.exists():
                st.image(str(LOGO_PATH), width=52)
        with col_title:
            st.markdown(
                f"<div style='font-size:1.18rem;font-weight:700;color:#FAF9F4;line-height:1.2;'>{APP_NAME}</div>"
                f"<div style='font-size:0.75rem;color:#E6EDE3;opacity:0.85;margin-top:2px;'>{APP_TAGLINE}</div>",
                unsafe_allow_html=True,
            )

        st.markdown(
            "<hr style='border:none;border-top:1px solid rgba(230,237,227,0.16);margin:0.85rem 0;'>",
            unsafe_allow_html=True,
        )

        st.markdown(
            "<div style='font-size:0.70rem;font-weight:600;letter-spacing:0.08em;"
            "text-transform:uppercase;color:#B68B55;margin-bottom:0.45rem;'>Navigation</div>",
            unsafe_allow_html=True,
        )

        for page_path, label in NAV_ITEMS:
            st.page_link(page_path, label=label, width="stretch")

        st.markdown(
            "<hr style='border:none;border-top:1px solid rgba(230,237,227,0.16);margin:1rem 0 0.85rem 0;'>",
            unsafe_allow_html=True,
        )

        device_label = str(get_device()).upper()
        history_count = len(st.session_state.get("prediction_history", []))
        st.markdown(
            f"""
            <div style="background-color:rgba(255,255,255,0.06);border:1px solid rgba(230,237,227,0.14);
                        border-radius:8px;padding:0.75rem 0.85rem;font-size:0.78rem;line-height:1.55;">
                <div style="font-weight:600;color:#B68B55;text-transform:uppercase;
                            font-size:0.68rem;letter-spacing:0.06em;margin-bottom:0.35rem;">
                    Inference Runtime
                </div>
                <div>Model: <strong>PyTorch ANN (34-64-64-7)</strong></div>
                <div>Compute Device: <strong>{device_label}</strong></div>
                <div>Session Predictions: <strong>{history_count}</strong></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
