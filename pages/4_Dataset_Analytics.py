"""Page 4: Dataset Exploration & Research."""

import pandas as pd
import streamlit as st

from components.charts import (
    create_class_distribution_chart,
    create_classwise_feature_plot,
    create_correlation_heatmap,
    create_feature_histogram,
    create_feature_scatter_plot,
)
from components.header import render_page_header
from components.metric_cards import render_kpi_cards
from utils.constants import FEATURE_COLUMNS, FEATURE_DESCRIPTIONS, FEATURE_GROUPS
from utils.data_loader import get_dataset_summary, load_dataset


render_page_header(
    title="Dataset Exploration & Research",
    subtitle="Interactive exploratory data analysis across all 898 date fruit records and 34 numerical descriptors.",
    badge="Exploratory Data Analysis",
)

try:
    df = load_dataset()
    summary = get_dataset_summary()
except Exception as exc:
    st.error(f"Failed to load DateFruit_Dataset.csv. Details: {exc}")
    st.stop()

# Section A: Dataset Overview
st.markdown("### A. Dataset Overview")
render_kpi_cards(
    [
        {"label": "Total Rows", "value": f"{summary['total_rows']:,}", "caption": "Complete fruit observations"},
        {"label": "Numerical Features", "value": f"{summary['total_features']}", "caption": "Morphology, color & wavelet"},
        {"label": "Target Classes", "value": f"{summary['num_classes']}", "caption": "Date fruit varieties", "accent": "gold"},
        {"label": "Missing / Duplicates", "value": f"{summary['missing_values']} / {summary['duplicate_rows']}", "caption": "Null cells / duplicate rows", "accent": "gold"},
    ]
)

st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

with st.expander("Inspect Column Data Types & Raw Dataset Preview", expanded=False):
    col_dt, col_prev = st.columns([1.2, 2.5], gap="large")
    with col_dt:
        dtype_df = pd.DataFrame(
            {"Column": df.columns, "Data Type": df.dtypes.astype(str).values, "Non-Null Count": df.notnull().sum().values}
        )
        st.dataframe(dtype_df, hide_index=True, width="stretch", height=320)
    with col_prev:
        st.dataframe(df.head(25), width="stretch", height=320)

st.markdown("---")

# Section B: Class Distribution
st.markdown("### B. Class Distribution & Balance Assessment")
col_bar, col_notes = st.columns([3, 2], gap="large")
with col_bar:
    st.plotly_chart(create_class_distribution_chart(summary["distribution_df"]), width="stretch")
with col_notes:
    dist_df = summary["distribution_df"]
    max_row = dist_df.iloc[0]
    min_row = dist_df.iloc[-1]
    imbalance_ratio = max_row["Count"] / min_row["Count"]

    st.dataframe(
        dist_df,
        hide_index=True,
        width="stretch",
        column_config={
            "Percentage": st.column_config.NumberColumn("Share (%)", format="%.2f%%"),
        },
    )
    st.markdown(
        f"""
        <div class="ds-card-cream">
            <div class="ds-section-title">Class Imbalance Note</div>
            <p style="font-size:0.86rem;line-height:1.55;margin:0;">
                The dataset exhibits moderate class imbalance: <strong>{max_row['Variety']}</strong> has the
                largest representation ({int(max_row['Count'])} records, {max_row['Percentage']:.2f}%), while
                <strong>{min_row['Variety']}</strong> has the fewest ({int(min_row['Count'])} records,
                {min_row['Percentage']:.2f}%), yielding a majority-to-minority ratio of
                <strong>{imbalance_ratio:.2f}:1</strong>. In the held-out test split, minority classes such as
                IRAQI (n = 10) and BERHI (n = 12) require careful interpretation of per-class precision and recall.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("---")

# Section C: Feature Analysis
st.markdown("### C. Single-Feature Distribution & Descriptive Statistics")
c_sel_col, c_bins_col = st.columns([2.5, 1])
with c_sel_col:
    selected_feature = st.selectbox(
        "Select Numerical Feature",
        options=FEATURE_COLUMNS,
        index=0,
        key="eda_single_feature",
    )
with c_bins_col:
    nbins = st.slider("Histogram Bins", min_value=10, max_value=60, value=30, step=5)

st.caption(FEATURE_DESCRIPTIONS.get(selected_feature, ""))
series = df[selected_feature]
render_kpi_cards(
    [
        {"label": "Minimum", "value": f"{series.min():,.4g}"},
        {"label": "Maximum", "value": f"{series.max():,.4g}"},
        {"label": "Mean", "value": f"{series.mean():,.4g}"},
        {"label": "Median", "value": f"{series.median():,.4g}", "accent": "gold"},
        {"label": "Std. Deviation", "value": f"{series.std():,.4g}", "accent": "gold"},
    ]
)
st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)
st.plotly_chart(create_feature_histogram(df, selected_feature, nbins=nbins), width="stretch")

st.markdown("---")

# Section D: Feature Comparison
st.markdown("### D. Bivariate Feature Comparison")
sc_1, sc_2 = st.columns(2, gap="medium")
with sc_1:
    x_feat = st.selectbox("X-Axis Feature", options=FEATURE_COLUMNS, index=0, key="eda_scatter_x")
with sc_2:
    y_feat = st.selectbox("Y-Axis Feature", options=FEATURE_COLUMNS, index=9, key="eda_scatter_y")

st.plotly_chart(create_feature_scatter_plot(df, x_feat, y_feat), width="stretch")

st.markdown("---")

# Section E: Correlation Analysis
st.markdown("### E. Correlation Analysis")
corr_scope = st.radio(
    "Feature Scope for Correlation Matrix",
    options=["All 34 Numerical Features"] + list(FEATURE_GROUPS.keys()),
    horizontal=True,
)
if corr_scope == "All 34 Numerical Features":
    corr_features = FEATURE_COLUMNS
else:
    corr_features = FEATURE_GROUPS[corr_scope]

st.plotly_chart(create_correlation_heatmap(df, corr_features), width="stretch")

st.markdown("---")

# Section F: Class-wise Feature Comparison
st.markdown("### F. Class-wise Feature Comparison")
cw_1, cw_2 = st.columns([2.5, 1.2], gap="medium")
with cw_1:
    cw_feature = st.selectbox(
        "Feature to Compare Across Varieties",
        options=FEATURE_COLUMNS,
        index=16,
        key="eda_classwise_feat",
    )
with cw_2:
    plot_type = st.radio(
        "Chart Style",
        options=["Box Plot", "Violin Plot"],
        horizontal=True,
    )

st.plotly_chart(create_classwise_feature_plot(df, cw_feature, plot_type=plot_type), width="stretch")
