"""Reusable KPI metric card components."""

import html
from typing import Any
import streamlit as st


def render_kpi_cards(metrics: list[dict[str, Any]]) -> None:
    """Render a responsive row of styled KPI cards.

    Each item in metrics supports: label, value, caption (optional), accent ('green'|'gold').
    """
    if not metrics:
        return

    cols = st.columns(len(metrics), gap="medium")
    for col, item in zip(cols, metrics):
        accent_class = "gold-accent" if item.get("accent") == "gold" else ""
        label = html.escape(str(item.get("label", "")))
        value = html.escape(str(item.get("value", "")))
        caption = html.escape(str(item.get("caption", "")))
        caption_html = f"<div class='ds-kpi-caption'>{caption}</div>" if caption else ""

        with col:
            st.markdown(
                f"""
                <div class="ds-kpi-card {accent_class}">
                    <div class="ds-kpi-label">{label}</div>
                    <div class="ds-kpi-value">{value}</div>
                    {caption_html}
                </div>
                """,
                unsafe_allow_html=True,
            )
