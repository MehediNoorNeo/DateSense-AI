"""Result display cards and fruit variety showcase components."""

import html
from typing import Any
import pandas as pd
import streamlit as st

from components.charts import create_probability_bar_chart
from utils.constants import CLASS_NAMES, VARIETY_METADATA
from utils.helpers import format_single_result_csv, interpret_prediction


def render_variety_showcase(df: pd.DataFrame) -> None:
    """Render the seven date fruit varieties with dataset-derived statistics."""
    total_records = len(df)
    summary_stats = df.groupby("Class").agg(
        count=("AREA", "count"),
        mean_area=("AREA", "mean"),
        mean_aspect=("ASPECT_RATIO", "mean"),
    )

    first_row = st.columns(4, gap="medium")
    second_row = st.columns(3, gap="medium")
    all_slots = list(first_row) + list(second_row)

    for slot, cls_name in zip(all_slots, CLASS_NAMES):
        meta = VARIETY_METADATA[cls_name]
        row = summary_stats.loc[cls_name]
        share_pct = (row["count"] / total_records) * 100.0

        with slot:
            st.markdown(
                f"""
                <div class="ds-variety-card">
                    <div class="ds-monogram" style="background-color:{meta['accent']};">
                        {html.escape(meta['code'])}
                    </div>
                    <div class="ds-variety-name">{html.escape(cls_name)}</div>
                    <div class="ds-variety-meta">
                        {int(row['count'])} samples ({share_pct:.1f}%) &middot; Avg Area: {row['mean_area']:,.0f}
                    </div>
                    <div class="ds-variety-note">{html.escape(meta['note'])}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_single_prediction_result(
    result: dict[str, Any],
    input_features: dict[str, float],
) -> None:
    """Render the full prediction summary, top-3 classes, chart, table, and CSV download."""
    pred_class = result["predicted_class"]
    conf_pct = result["confidence_pct"]

    st.markdown(
        f"""
        <div class="ds-result-banner">
            <div class="ds-result-label">Predicted Date Fruit Variety (Argmax of Logits)</div>
            <div class="ds-result-class">{html.escape(pred_class)}</div>
            <div class="ds-result-conf">
                Model Predicted Probability (Softmax Confidence): <strong>{conf_pct:.2f}%</strong>
                <span style="color:#7B857C;"> &mdash; represents relative model probability, not a guarantee of correctness.</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("#### Top Three Predicted Classes")
    top_cols = st.columns(3, gap="medium")
    rank_labels = ["1st Choice", "2nd Choice", "3rd Choice"]
    for idx, (col, (cls_name, prob_pct)) in enumerate(zip(top_cols, result["top_3"])):
        accent = "gold-accent" if idx == 0 else ""
        with col:
            st.markdown(
                f"""
                <div class="ds-kpi-card {accent}">
                    <div class="ds-kpi-label">{rank_labels[idx]}</div>
                    <div class="ds-kpi-value" style="font-size:1.45rem;">{html.escape(cls_name)}</div>
                    <div class="ds-kpi-caption">Softmax probability: <strong>{prob_pct:.2f}%</strong></div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height:0.75rem;'></div>", unsafe_allow_html=True)

    col_chart, col_table = st.columns([3, 2], gap="large")
    with col_chart:
        fig = create_probability_bar_chart(result["sorted_probabilities_pct"])
        st.plotly_chart(fig, width="stretch")

    with col_table:
        st.markdown("#### Class Probability Breakdown")
        prob_df = pd.DataFrame(
            [
                {
                    "Variety": cls_name,
                    "Probability (%)": round(prob_pct, 2),
                }
                for cls_name, prob_pct in result["sorted_probabilities_pct"]
            ]
        )
        st.dataframe(
            prob_df,
            hide_index=True,
            width="stretch",
            column_config={
                "Probability (%)": st.column_config.ProgressColumn(
                    "Probability (%)",
                    format="%.2f%%",
                    min_value=0.0,
                    max_value=100.0,
                )
            },
        )

    st.info(interpret_prediction(result))

    csv_bytes = format_single_result_csv(result, input_features)
    st.download_button(
        label="Download Prediction Result (CSV)",
        data=csv_bytes,
        file_name=f"datesense_prediction_{pred_class.lower()}.csv",
        mime="text/csv",
    )
