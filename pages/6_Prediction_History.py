"""Page 6: Classification History (Session-Scoped)."""

import streamlit as st

from components.header import render_page_header
from components.metric_cards import render_kpi_cards
from utils.constants import CLASS_NAMES
from utils.helpers import clear_prediction_history, get_prediction_history_df


render_page_header(
    title="Classification History",
    subtitle="Inspect, filter, and export predictions generated during your current DateSense AI session.",
    badge="Session Activity Log",
)

st.info(
    "Session Scope Notice: Classification history is stored temporarily in `st.session_state` for the "
    "active browser session only and does not persist across server restarts or separate user sessions."
)

history_df = get_prediction_history_df()

if history_df.empty:
    st.markdown(
        """
        <div class="ds-empty-state" style="margin-top:0.75rem;">
            <div class="ds-empty-title">Your Session Classification Log Is Empty</div>
            <p class="ds-empty-text">
                Use <strong>Single Classification</strong> or <strong>Batch Classification</strong> to analyze date fruit
                measurements. Every prediction made in this session will appear here.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    col_a, col_b, _ = st.columns([1.4, 1.4, 2.2])
    with col_a:
        if st.button("Go to Single Classification", type="primary", width="stretch"):
            st.switch_page("pages/2_Single_Classification.py")
    with col_b:
        if st.button("Go to Batch Classification", width="stretch"):
            st.switch_page("pages/3_Batch_Classification.py")
    st.stop()

# Summary KPIs
render_kpi_cards(
    [
        {"label": "Session Predictions", "value": f"{len(history_df):,}", "caption": "Total logged in current session"},
        {"label": "Unique Varieties Predicted", "value": f"{history_df['Predicted Class'].nunique()}", "caption": "Out of 7 cultivars"},
        {"label": "Average Confidence", "value": f"{history_df['Confidence (%)'].mean():.2f}%", "caption": "Mean softmax probability", "accent": "gold"},
        {"label": "Latest Prediction", "value": str(history_df.iloc[0]["Predicted Class"]), "caption": str(history_df.iloc[0]["Timestamp"]), "accent": "gold"},
    ]
)

st.markdown("<div style='height:0.85rem;'></div>", unsafe_allow_html=True)

# Search, Filter, and Sort controls
f1, f2, f3 = st.columns([2, 2, 1.5], gap="medium")
with f1:
    search_query = st.text_input(
        "Search by Prediction ID, Method, or Notes",
        placeholder="e.g. DS-0001 or Batch CSV",
    ).strip()
with f2:
    selected_varieties = st.multiselect(
        "Filter by Predicted Variety",
        options=CLASS_NAMES,
        default=[],
        placeholder="All varieties",
    )
with f3:
    sort_option = st.selectbox(
        "Sort By",
        options=[
            "Newest First",
            "Oldest First",
            "Confidence (High to Low)",
            "Confidence (Low to High)",
            "Variety (A to Z)",
        ],
    )

filtered_df = history_df.copy()

if search_query:
    q = search_query.lower()
    mask = (
        filtered_df["Prediction ID"].astype(str).str.lower().str.contains(q, na=False)
        | filtered_df["Input Method"].astype(str).str.lower().str.contains(q, na=False)
        | filtered_df["Predicted Class"].astype(str).str.lower().str.contains(q, na=False)
        | filtered_df["Notes"].astype(str).str.lower().str.contains(q, na=False)
    )
    filtered_df = filtered_df[mask]

if selected_varieties:
    filtered_df = filtered_df[filtered_df["Predicted Class"].isin(selected_varieties)]

if sort_option == "Newest First":
    filtered_df = filtered_df.sort_values(by=["Timestamp", "Prediction ID"], ascending=[False, False])
elif sort_option == "Oldest First":
    filtered_df = filtered_df.sort_values(by=["Timestamp", "Prediction ID"], ascending=[True, True])
elif sort_option == "Confidence (High to Low)":
    filtered_df = filtered_df.sort_values(by="Confidence (%)", ascending=False)
elif sort_option == "Confidence (Low to High)":
    filtered_df = filtered_df.sort_values(by="Confidence (%)", ascending=True)
elif sort_option == "Variety (A to Z)":
    filtered_df = filtered_df.sort_values(by="Predicted Class", ascending=True)

st.caption(f"Showing {len(filtered_df):,} of {len(history_df):,} session record(s).")

st.dataframe(
    filtered_df,
    hide_index=True,
    width="stretch",
    column_config={
        "Confidence (%)": st.column_config.NumberColumn("Confidence (%)", format="%.2f%%"),
    },
)

st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

col_export, col_clear_area = st.columns([1.5, 2.5], gap="large")
with col_export:
    export_bytes = filtered_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Export Filtered History (CSV)",
        data=export_bytes,
        file_name="datesense_session_history.csv",
        mime="text/csv",
        type="primary",
        width="stretch",
    )

with col_clear_area:
    with st.expander("Clear Session History", expanded=False):
        confirm_clear = st.checkbox(
            "I confirm I want to permanently clear all prediction records in this session.",
            key="confirm_clear_history",
        )
        if st.button("Clear All History", disabled=not confirm_clear):
            clear_prediction_history()
            st.success("Session prediction history cleared.")
            st.rerun()
