"""Page 1: Overview Dashboard."""

import streamlit as st

from components.charts import create_class_distribution_chart
from components.header import render_page_header
from components.metric_cards import render_kpi_cards
from components.result_cards import render_variety_showcase
from utils.constants import MODEL_SPEC
from utils.data_loader import get_dataset_summary, load_dataset
from utils.helpers import get_prediction_history_df
from utils.prediction import evaluate_model_on_original_splits


render_page_header(
    title="Welcome to DateSense AI",
    subtitle="Explore date fruit classification, dataset insights, and intelligent agricultural analytics.",
    badge="Agricultural Research Platform",
)

try:
    df = load_dataset()
    summary = get_dataset_summary()
    eval_metrics = evaluate_model_on_original_splits()
except Exception as exc:
    st.error(
        "Unable to initialize the DateSense AI dataset or ANN model. "
        f"Details: {exc}"
    )
    st.stop()

# Four primary KPI cards
render_kpi_cards(
    [
        {
            "label": "Dataset Records",
            "value": f"{summary['total_rows']:,}",
            "caption": "Verified morphological & color samples",
        },
        {
            "label": "Input Features",
            "value": f"{summary['total_features']}",
            "caption": "Shape, color, and wavelet descriptors",
        },
        {
            "label": "Fruit Varieties",
            "value": f"{summary['num_classes']}",
            "caption": "Cultivar target classes",
            "accent": "gold",
        },
        {
            "label": "Test Accuracy",
            "value": f"{MODEL_SPEC['test_accuracy_pct']:.2f}%",
            "caption": f"Held-out test split (n = {MODEL_SPEC['test_samples']})",
            "accent": "gold",
        },
    ]
)

st.markdown("<div style='height:1.1rem;'></div>", unsafe_allow_html=True)

# Section A & B: Dataset Class Distribution + Model Performance Summary
col_dist, col_perf = st.columns([3, 2], gap="large")

with col_dist:
    st.markdown(
        "<div class='ds-card'>"
        "<div class='ds-section-title'>A. Dataset Class Distribution</div>"
        "<div class='ds-section-desc'>Sample counts and percentage share across all seven date fruit varieties.</div>"
        "</div>",
        unsafe_allow_html=True,
    )
    fig_dist = create_class_distribution_chart(summary["distribution_df"])
    st.plotly_chart(fig_dist, width="stretch")

with col_perf:
    train_pct = eval_metrics["train_accuracy_pct"]
    test_pct = eval_metrics["test_accuracy_pct"]
    gap_pct = eval_metrics["accuracy_gap_pct"]

    st.markdown(
        f"""
        <div class="ds-card">
            <div class="ds-section-title">B. Model Performance Summary</div>
            <div class="ds-section-desc">
                Verified experimental results from the trained PyTorch ANN
                (34 &rarr; 64 &rarr; 64 &rarr; 7, 100 epochs, Adam).
            </div>
            <div style="display:grid;grid-template-columns:1fr 1fr;gap:0.75rem;margin-bottom:0.9rem;">
                <div style="background:#FAF9F4;border:1px solid #DCE3D8;border-radius:8px;padding:0.85rem;">
                    <div style="font-size:0.73rem;font-weight:600;text-transform:uppercase;color:#7B857C;">
                        Training Accuracy
                    </div>
                    <div style="font-size:1.55rem;font-weight:700;color:#244C38;font-variant-numeric:tabular-nums;">
                        {train_pct:.2f}%
                    </div>
                    <div style="font-size:0.77rem;color:#7B857C;">n = {eval_metrics['train_samples']} samples</div>
                </div>
                <div style="background:#FAF9F4;border:1px solid #DCE3D8;border-radius:8px;padding:0.85rem;">
                    <div style="font-size:0.73rem;font-weight:600;text-transform:uppercase;color:#7B857C;">
                        Testing Accuracy
                    </div>
                    <div style="font-size:1.55rem;font-weight:700;color:#B68B55;font-variant-numeric:tabular-nums;">
                        {test_pct:.2f}%
                    </div>
                    <div style="font-size:0.77rem;color:#7B857C;">n = {eval_metrics['test_samples']} samples</div>
                </div>
            </div>
            <div style="background:#F4EFDF;border:1px solid #E2D9C2;border-radius:8px;padding:0.85rem;font-size:0.85rem;line-height:1.55;">
                <strong>Train&ndash;Test Accuracy Difference: {gap_pct:.2f} percentage points</strong><br>
                These figures reflect the existing experiment's evaluation on the 80/20 split
                (<code>random_state=42</code>). The {gap_pct:.2f} pp gap indicates slight overfitting to
                the training set while maintaining strong generalization (macro F1: {eval_metrics['macro_avg']['f1_score']:.2f},
                weighted F1: {eval_metrics['weighted_avg']['f1_score']:.2f}).
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# Section C: Fruit Variety Showcase
st.markdown("### C. Fruit Variety Showcase")
st.caption(
    "The seven target cultivars represented in the Date Fruit Dataset, with observed sample counts and mean pixel area."
)
render_variety_showcase(df)

st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)

# Section D: Recent Classification Activity
st.markdown("### D. Recent Classification Activity")
history_df = get_prediction_history_df()
if history_df.empty:
    st.markdown(
        """
        <div class="ds-empty-state">
            <div class="ds-empty-title">No Classifications Recorded in This Session</div>
            <p class="ds-empty-text">
                Run an individual fruit analysis or upload a structured CSV batch to view recent predictions here.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
else:
    recent_df = history_df[["Prediction ID", "Predicted Class", "Confidence (%)", "Timestamp", "Input Method"]].head(8)
    st.dataframe(
        recent_df,
        hide_index=True,
        width="stretch",
        column_config={
            "Confidence (%)": st.column_config.NumberColumn("Confidence (%)", format="%.2f%%"),
        },
    )

st.markdown("<div style='height:0.9rem;'></div>", unsafe_allow_html=True)

# Section E: Quick Actions
st.markdown("### E. Quick Actions")
q1, q2, q3, q4 = st.columns(4, gap="medium")
with q1:
    if st.button("Classify a Fruit", type="primary", width="stretch"):
        st.switch_page("pages/2_Single_Classification.py")
with q2:
    if st.button("Upload CSV Dataset", width="stretch"):
        st.switch_page("pages/3_Batch_Classification.py")
with q3:
    if st.button("Explore Dataset", width="stretch"):
        st.switch_page("pages/4_Dataset_Analytics.py")
with q4:
    if st.button("View Model Performance", width="stretch"):
        st.switch_page("pages/5_Model_Performance.py")
