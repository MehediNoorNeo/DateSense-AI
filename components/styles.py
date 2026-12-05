"""Custom CSS design system for DateSense AI."""

import streamlit as st

from utils.constants import COLORS


def inject_custom_css() -> None:
    """Apply the DateSense AI agricultural research visual design tokens."""
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

        :root {{
            --ds-forest: {COLORS['forest_green']};
            --ds-deep: {COLORS['deep_green']};
            --ds-sage: {COLORS['sage_green']};
            --ds-soft: {COLORS['soft_green']};
            --ds-cream: {COLORS['warm_cream']};
            --ds-offwhite: {COLORS['off_white']};
            --ds-gold: {COLORS['harvest_gold']};
            --ds-text: {COLORS['dark_text']};
            --ds-muted: {COLORS['muted_text']};
            --ds-border: {COLORS['border_subtle']};
        }}

        html, body, [class*="css"] {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            color: var(--ds-text);
        }}

        .stApp {{
            background-color: var(--ds-offwhite);
        }}

        .block-container {{
            padding-top: 2rem;
            padding-bottom: 3rem;
            max-width: 1240px;
        }}

        /* Sidebar styling */
        section[data-testid="stSidebar"] {{
            background-color: var(--ds-deep);
            border-right: 1px solid rgba(230, 237, 227, 0.14);
        }}

        section[data-testid="stSidebar"] * {{
            color: var(--ds-offwhite);
        }}

        section[data-testid="stSidebar"] [data-testid="stPageLink-NavLink"] {{
            border-radius: 8px;
            padding: 0.5rem 0.75rem;
            margin-bottom: 0.2rem;
            transition: background-color 0.15s ease, border-color 0.15s ease;
            border: 1px solid transparent;
        }}

        section[data-testid="stSidebar"] [data-testid="stPageLink-NavLink"]:hover {{
            background-color: rgba(230, 237, 227, 0.10);
            border-color: rgba(182, 139, 85, 0.35);
        }}

        section[data-testid="stSidebar"] [data-testid="stPageLink-NavLink"][aria-current="page"] {{
            background-color: var(--ds-forest);
            border-left: 3px solid var(--ds-gold);
            font-weight: 600;
        }}

        /* Typography hierarchy */
        h1, h2, h3, h4 {{
            font-family: 'Inter', sans-serif;
            color: var(--ds-deep);
            letter-spacing: -0.015em;
        }}

        /* Page header */
        .ds-page-header {{
            background-color: #FFFFFF;
            border: 1px solid var(--ds-border);
            border-left: 5px solid var(--ds-forest);
            border-radius: 10px;
            padding: 1.35rem 1.6rem;
            margin-bottom: 1.5rem;
        }}

        .ds-badge {{
            display: inline-block;
            background-color: var(--ds-soft);
            color: var(--ds-forest);
            border: 1px solid #C9D8C5;
            font-size: 0.72rem;
            font-weight: 600;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            padding: 0.2rem 0.6rem;
            border-radius: 999px;
            margin-bottom: 0.55rem;
        }}

        .ds-page-title {{
            font-size: 1.75rem;
            font-weight: 700;
            color: var(--ds-deep);
            margin: 0 0 0.3rem 0;
            line-height: 1.25;
        }}

        .ds-page-subtitle {{
            font-size: 0.96rem;
            color: var(--ds-muted);
            margin: 0;
            line-height: 1.5;
        }}

        /* KPI cards */
        .ds-kpi-card {{
            background-color: #FFFFFF;
            border: 1px solid var(--ds-border);
            border-top: 3px solid var(--ds-forest);
            border-radius: 10px;
            padding: 1.05rem 1.2rem;
            height: 100%;
        }}

        .ds-kpi-card.gold-accent {{
            border-top-color: var(--ds-gold);
        }}

        .ds-kpi-label {{
            font-size: 0.75rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: var(--ds-muted);
            margin-bottom: 0.45rem;
        }}

        .ds-kpi-value {{
            font-size: 1.75rem;
            font-weight: 700;
            color: var(--ds-deep);
            font-variant-numeric: tabular-nums;
            line-height: 1.15;
            margin-bottom: 0.3rem;
        }}

        .ds-kpi-caption {{
            font-size: 0.8rem;
            color: var(--ds-muted);
            line-height: 1.35;
        }}

        /* Section cards */
        .ds-card {{
            background-color: #FFFFFF;
            border: 1px solid var(--ds-border);
            border-radius: 10px;
            padding: 1.25rem 1.35rem;
            margin-bottom: 1rem;
        }}

        .ds-card-cream {{
            background-color: var(--ds-cream);
            border: 1px solid #E2D9C2;
            border-radius: 10px;
            padding: 1.25rem 1.35rem;
            margin-bottom: 1rem;
        }}

        .ds-section-title {{
            font-size: 1.08rem;
            font-weight: 600;
            color: var(--ds-deep);
            margin: 0 0 0.25rem 0;
        }}

        .ds-section-desc {{
            font-size: 0.86rem;
            color: var(--ds-muted);
            margin: 0 0 0.9rem 0;
        }}

        /* Variety cards */
        .ds-variety-card {{
            background-color: #FFFFFF;
            border: 1px solid var(--ds-border);
            border-radius: 10px;
            padding: 1rem 1.05rem;
            height: 100%;
            margin-bottom: 0.75rem;
        }}

        .ds-monogram {{
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 38px;
            height: 38px;
            border-radius: 8px;
            color: #FFFFFF;
            font-weight: 700;
            font-size: 0.78rem;
            letter-spacing: 0.04em;
            margin-bottom: 0.6rem;
        }}

        .ds-variety-name {{
            font-size: 1rem;
            font-weight: 700;
            color: var(--ds-deep);
            margin-bottom: 0.2rem;
        }}

        .ds-variety-meta {{
            font-size: 0.78rem;
            font-weight: 600;
            color: var(--ds-forest);
            margin-bottom: 0.45rem;
            font-variant-numeric: tabular-nums;
        }}

        .ds-variety-note {{
            font-size: 0.81rem;
            color: var(--ds-muted);
            line-height: 1.45;
        }}

        /* Result banner */
        .ds-result-banner {{
            background-color: var(--ds-soft);
            border: 1px solid #C2D4BC;
            border-left: 5px solid var(--ds-forest);
            border-radius: 10px;
            padding: 1.25rem 1.4rem;
            margin-bottom: 1.25rem;
        }}

        .ds-result-label {{
            font-size: 0.75rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: var(--ds-forest);
            margin-bottom: 0.25rem;
        }}

        .ds-result-class {{
            font-size: 2rem;
            font-weight: 700;
            color: var(--ds-deep);
            line-height: 1.15;
        }}

        .ds-result-conf {{
            font-size: 0.95rem;
            color: var(--ds-text);
            margin-top: 0.35rem;
            font-variant-numeric: tabular-nums;
        }}

        /* Empty state */
        .ds-empty-state {{
            background-color: var(--ds-cream);
            border: 1px dashed var(--ds-gold);
            border-radius: 10px;
            padding: 1.75rem 1.5rem;
            text-align: center;
        }}

        .ds-empty-title {{
            font-size: 1rem;
            font-weight: 600;
            color: var(--ds-deep);
            margin-bottom: 0.35rem;
        }}

        .ds-empty-text {{
            font-size: 0.88rem;
            color: var(--ds-muted);
            margin: 0;
        }}

        /* Primary buttons */
        .stButton > button[kind="primary"],
        .stFormSubmitButton > button[kind="primary"] {{
            background-color: var(--ds-forest);
            border-color: var(--ds-forest);
            color: #FFFFFF;
            font-weight: 600;
            border-radius: 8px;
        }}

        .stButton > button[kind="primary"]:hover,
        .stFormSubmitButton > button[kind="primary"]:hover {{
            background-color: var(--ds-deep);
            border-color: var(--ds-deep);
            color: #FFFFFF;
        }}

        .stButton > button {{
            border-radius: 8px;
            font-weight: 500;
        }}

        /* Architecture diagram */
        .ds-arch-flow {{
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: center;
            gap: 0.6rem;
            padding: 1rem 0.5rem;
        }}

        .ds-arch-box {{
            background-color: #FFFFFF;
            border: 1px solid var(--ds-border);
            border-top: 3px solid var(--ds-forest);
            border-radius: 8px;
            padding: 0.85rem 1rem;
            min-width: 155px;
            text-align: center;
        }}

        .ds-arch-box.output {{
            border-top-color: var(--ds-gold);
            background-color: var(--ds-cream);
        }}

        .ds-arch-title {{
            font-size: 0.86rem;
            font-weight: 700;
            color: var(--ds-deep);
        }}

        .ds-arch-sub {{
            font-size: 0.77rem;
            color: var(--ds-muted);
            margin-top: 0.2rem;
        }}

        .ds-arch-arrow {{
            font-size: 1.25rem;
            font-weight: 700;
            color: var(--ds-gold);
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )
