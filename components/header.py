"""Consistent page header component."""

import html
import streamlit as st


def render_page_header(
    title: str,
    subtitle: str,
    badge: str | None = None,
) -> None:
    """Render a standardized DateSense AI page header."""
    safe_title = html.escape(title)
    safe_subtitle = html.escape(subtitle)
    badge_html = (
        f"<div class='ds-badge'>{html.escape(badge)}</div>" if badge else ""
    )

    st.markdown(
        f"""
        <div class="ds-page-header">
            {badge_html}
            <h1 class="ds-page-title">{safe_title}</h1>
            <p class="ds-page-subtitle">{safe_subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
