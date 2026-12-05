"""Page 5: ANN Model Evaluation."""

import pandas as pd
import streamlit as st

from components.charts import (
    create_accuracy_comparison_chart,
    create_confusion_matrix_chart,
    create_training_loss_chart,
)
from components.header import render_page_header
from components.metric_cards import render_kpi_cards
from utils.constants import (
    CONFUSION_MATRIX_IMAGE_PATH,
    MODEL_SPEC,
    TRAINING_LOSS_IMAGE_PATH,
)
from utils.prediction import evaluate_model_on_original_splits


render_page_header(
    title="ANN Model Evaluation",
    subtitle="Transparent inspection of the trained PyTorch Artificial Neural Network architecture, training dynamics, and test-split performance.",
    badge="Verified Experimental Evaluation",
)

try:
    eval_metrics = evaluate_model_on_original_splits()
except Exception as exc:
    st.error(
        "Unable to evaluate the saved ANN model against the reconstructed dataset split. "
        f"Details: {exc}"
    )
    st.stop()

# Section A: Model Information
st.markdown("### A. Model Specification")
render_kpi_cards(
    [
        {"label": "Architecture", "value": "34 → 64 → 64 → 7", "caption": "Fully connected tabular ANN"},
        {"label": "Framework", "value": MODEL_SPEC["framework"], "caption": "Inference in eval & inference_mode"},
        {"label": "Optimizer / Loss", "value": "Adam / CE", "caption": f"{MODEL_SPEC['epochs']} epochs · batch size {MODEL_SPEC['batch_size']}", "accent": "gold"},
        {"label": "Test Accuracy", "value": f"{eval_metrics['test_accuracy_pct']:.2f}%", "caption": f"170 / {eval_metrics['test_samples']} test records correct", "accent": "gold"},
    ]
)

st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)

spec_left, spec_right = st.columns(2, gap="medium")
with spec_left:
    spec_df_1 = pd.DataFrame(
        [
            {"Parameter": "Model Name", "Value": MODEL_SPEC["model_name"]},
            {"Parameter": "Framework", "Value": MODEL_SPEC["framework"]},
            {"Parameter": "Input Neurons", "Value": str(MODEL_SPEC["input_features"])},
            {"Parameter": "Hidden Layer 1", "Value": f"{MODEL_SPEC['hidden_layer_1']} neurons ({MODEL_SPEC['activation']})"},
            {"Parameter": "Hidden Layer 2", "Value": f"{MODEL_SPEC['hidden_layer_2']} neurons ({MODEL_SPEC['activation']})"},
        ]
    )
    st.dataframe(spec_df_1, hide_index=True, width="stretch")

with spec_right:
    spec_df_2 = pd.DataFrame(
        [
            {"Parameter": "Output Neurons", "Value": f"{MODEL_SPEC['output_classes']} (raw logits)"},
            {"Parameter": "Activation Function", "Value": MODEL_SPEC["activation"]},
            {"Parameter": "Optimizer", "Value": MODEL_SPEC["optimizer"]},
            {"Parameter": "Loss Function", "Value": MODEL_SPEC["loss_function"]},
            {"Parameter": "Training Schedule", "Value": f"{MODEL_SPEC['epochs']} epochs (batch size {MODEL_SPEC['batch_size']})"},
        ]
    )
    st.dataframe(spec_df_2, hide_index=True, width="stretch")

st.markdown("---")

# Section F (also placed prominently) / Section B & C
st.markdown("### B. Training Loss Curve")
tab_loss_plotly, tab_loss_img = st.tabs(["Interactive Loss Curve (Exact Notebook History)", "Original Training Loss Figure"])
with tab_loss_plotly:
    st.plotly_chart(create_training_loss_chart(), width="stretch")
    st.caption(
        "Plotted directly from the 100-epoch CrossEntropyLoss values recorded in ANN_classifier.ipynb "
        "(epoch 1: 1.5994 → epoch 100: 0.0310)."
    )
with tab_loss_img:
    if TRAINING_LOSS_IMAGE_PATH.exists():
        st.image(
            str(TRAINING_LOSS_IMAGE_PATH),
            caption="Original training loss plot saved in assets/ann_training_loss.png",
            width="stretch",
        )
    else:
        st.info("Original image asset 'assets/ann_training_loss.png' is not present in this environment.")

st.markdown("---")

st.markdown("### C. Confusion Matrix")
tab_cm_plotly, tab_cm_img = st.tabs(["Interactive Confusion Matrix (Test Split)", "Original Confusion Matrix Figure"])
with tab_cm_plotly:
    fig_cm = create_confusion_matrix_chart(
        eval_metrics["confusion_matrix"],
        eval_metrics["class_names"],
    )
    st.plotly_chart(fig_cm, width="stretch")
    st.caption(
        "Computed directly by evaluating models/ann_model.pth on the reconstructed 20% test split "
        f"(random_state={MODEL_SPEC['random_state']}, n={eval_metrics['test_samples']})."
    )
with tab_cm_img:
    if CONFUSION_MATRIX_IMAGE_PATH.exists():
        st.image(
            str(CONFUSION_MATRIX_IMAGE_PATH),
            caption="Original confusion matrix plot saved in assets/confusion_matrix.png",
            width="stretch",
        )
    else:
        st.info("Original image asset 'assets/confusion_matrix.png' is not present in this environment.")

st.markdown("---")

# Section D: Classification Report
st.markdown("### D. Classification Report (Held-Out Test Split)")
report_df = eval_metrics["classification_report_df"].copy()
summary_rows = pd.DataFrame(
    [
        {
            "Class": "Accuracy (Overall)",
            "Precision": None,
            "Recall": None,
            "F1-score": eval_metrics["overall_accuracy_rounded"],
            "Support": eval_metrics["test_samples"],
        },
        {
            "Class": "Macro Average",
            "Precision": eval_metrics["macro_avg"]["precision"],
            "Recall": eval_metrics["macro_avg"]["recall"],
            "F1-score": eval_metrics["macro_avg"]["f1_score"],
            "Support": eval_metrics["macro_avg"]["support"],
        },
        {
            "Class": "Weighted Average",
            "Precision": eval_metrics["weighted_avg"]["precision"],
            "Recall": eval_metrics["weighted_avg"]["recall"],
            "F1-score": eval_metrics["weighted_avg"]["f1_score"],
            "Support": eval_metrics["weighted_avg"]["support"],
        },
    ]
)

col_rep_1, col_rep_2 = st.columns([3, 2], gap="large")
with col_rep_1:
    st.dataframe(
        report_df,
        hide_index=True,
        width="stretch",
        column_config={
            "Precision": st.column_config.NumberColumn("Precision", format="%.2f"),
            "Recall": st.column_config.NumberColumn("Recall", format="%.2f"),
            "F1-score": st.column_config.NumberColumn("F1-score", format="%.2f"),
        },
    )
with col_rep_2:
    st.dataframe(
        summary_rows,
        hide_index=True,
        width="stretch",
        column_config={
            "Precision": st.column_config.NumberColumn("Precision", format="%.2f"),
            "Recall": st.column_config.NumberColumn("Recall", format="%.2f"),
            "F1-score": st.column_config.NumberColumn("F1-score", format="%.2f"),
        },
    )

st.markdown("---")

# Section E: Accuracy Comparison
st.markdown("### E. Training vs. Testing Accuracy Comparison")
acc_col_1, acc_col_2 = st.columns([3, 2], gap="large")
with acc_col_1:
    fig_acc = create_accuracy_comparison_chart(
        eval_metrics["train_accuracy_pct"],
        eval_metrics["test_accuracy_pct"],
    )
    st.plotly_chart(fig_acc, width="stretch")
with acc_col_2:
    st.markdown(
        f"""
        <div class="ds-card-cream">
            <div class="ds-section-title">Generalization Interpretation</div>
            <p style="font-size:0.87rem;line-height:1.6;margin-bottom:0.6rem;">
                The trained ANN achieves <strong>{eval_metrics['train_accuracy_pct']:.2f}%</strong> on the training
                split (n = {eval_metrics['train_samples']}) and <strong>{eval_metrics['test_accuracy_pct']:.2f}%</strong>
                on the held-out test split (n = {eval_metrics['test_samples']}), a difference of
                <strong>{eval_metrics['accuracy_gap_pct']:.2f} percentage points</strong>.
            </p>
            <p style="font-size:0.87rem;line-height:1.6;margin:0;">
                A positive train&ndash;test gap indicates mild specialization to training patterns and potential
                generalization limitations on overlapping cultivars (for example, <strong>DEGLET</strong> recall is 0.80
                and <strong>IRAQI</strong> precision is 0.71 due to 3 ROTANA samples and 1 BERHI sample predicted as IRAQI).
                Accuracy should therefore be interpreted alongside the confusion matrix and per-class F1-scores.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("---")

# Section F: Model Architecture Visualization
st.markdown("### F. Model Architecture Diagram")
st.markdown(
    """
    <div class="ds-card">
        <div class="ds-section-title">Feedforward Tabular ANN Topology (Multilayer Perceptron)</div>
        <div class="ds-section-desc">
            Processes 34 standardized numerical morphological, color, and wavelet descriptors.
            This is a tabular feedforward neural network, not a convolutional neural network (CNN) or image classifier.
        </div>
        <div class="ds-arch-flow">
            <div class="ds-arch-box">
                <div class="ds-arch-title">Input Layer (34)</div>
                <div class="ds-arch-sub">34 StandardScaler-normalized numerical features</div>
            </div>
            <div class="ds-arch-arrow">&rarr;</div>
            <div class="ds-arch-box">
                <div class="ds-arch-title">Dense (64) + ReLU</div>
                <div class="ds-arch-sub">Linear(34, 64) &middot; 2,240 parameters</div>
            </div>
            <div class="ds-arch-arrow">&rarr;</div>
            <div class="ds-arch-box">
                <div class="ds-arch-title">Dense (64) + ReLU</div>
                <div class="ds-arch-sub">Linear(64, 64) &middot; 4,160 parameters</div>
            </div>
            <div class="ds-arch-arrow">&rarr;</div>
            <div class="ds-arch-box output">
                <div class="ds-arch-title">Output Layer (7)</div>
                <div class="ds-arch-sub">Linear(64, 7) raw logits &middot; Softmax at inference</div>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)
