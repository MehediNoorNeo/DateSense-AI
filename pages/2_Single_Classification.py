"""Page 2: Individual Fruit Classification."""

import streamlit as st

from components.header import render_page_header
from components.result_cards import render_single_prediction_result
from utils.constants import FEATURE_COLUMNS, FEATURE_DESCRIPTIONS, FEATURE_GROUPS
from utils.data_loader import get_feature_ranges
from utils.helpers import generate_prediction_history
from utils.model_loader import load_model
from utils.prediction import predict_single
from utils.preprocessing import load_preprocessor
from utils.validation import validate_input


def _reset_feature_inputs() -> None:
    """Clear all 34 single-classification input fields back to empty state."""
    for feat in FEATURE_COLUMNS:
        st.session_state[f"single_input_{feat}"] = None
    st.session_state["last_single_result"] = None
    st.session_state["last_single_inputs"] = None


def _load_heldout_test_sample(sample_idx: int, preprocessor) -> None:
    """Populate the 34 inputs with an actual record from the held-out test split."""
    row = preprocessor.X_test.iloc[sample_idx]
    for feat in FEATURE_COLUMNS:
        st.session_state[f"single_input_{feat}"] = float(row[feat])


render_page_header(
    title="Individual Fruit Classification",
    subtitle="Enter the numerical characteristics of a date fruit to identify its most likely variety.",
    badge="Single-Record ANN Inference",
)

try:
    load_model()
    preprocessor = load_preprocessor()
    feature_ranges = get_feature_ranges()
except Exception as exc:
    st.error(
        "Model or preprocessing reconstruction failed. Predictions are disabled to prevent "
        f"unscaled or invalid inference. Details: {exc}"
    )
    st.stop()

# Ensure session keys exist with empty None state by default
for feat in FEATURE_COLUMNS:
    key = f"single_input_{feat}"
    if key not in st.session_state:
        st.session_state[key] = None

# Optional helper bar: load a verified held-out test sample or reset all fields
with st.container():
    col_sample_sel, col_load_btn, col_reset_btn = st.columns([3, 1.5, 1.2], vertical_alignment="bottom")
    with col_sample_sel:
        test_options = list(range(len(preprocessor.X_test)))
        selected_sample_idx = st.selectbox(
            "Optional: Inspect a Held-Out Test Split Sample (for verification)",
            options=test_options,
            format_func=lambda idx: (
                f"Test Sample #{idx + 1} "
                f"(True Variety: {preprocessor.label_encoder.inverse_transform([preprocessor.y_test[idx]])[0]})"
            ),
            help="Loads actual measured features from the 180-record test split without modifying the scaler.",
        )
    with col_load_btn:
        st.button(
            "Load Test Sample",
            width="stretch",
            on_click=_load_heldout_test_sample,
            args=(selected_sample_idx, preprocessor),
        )
    with col_reset_btn:
        st.button(
            "Reset Inputs",
            width="stretch",
            on_click=_reset_feature_inputs,
        )

st.markdown("<div style='height:0.4rem;'></div>", unsafe_allow_html=True)

with st.form("single_fruit_classification_form", clear_on_submit=False):
    st.markdown(
        "<div style='font-size:0.88rem;color:#7B857C;margin-bottom:0.75rem;'>"
        "All 34 numerical descriptors are required. Empty fields are intentionally left blank until measured values are provided."
        "</div>",
        unsafe_allow_html=True,
    )

    group_items = list(FEATURE_GROUPS.items())
    for group_idx, (group_name, group_features) in enumerate(group_items):
        expanded = group_idx < 2
        with st.expander(f"{group_name} ({len(group_features)} features)", expanded=expanded):
            cols = st.columns(3, gap="medium")
            for idx, feat in enumerate(group_features):
                stats = feature_ranges[feat]
                desc = FEATURE_DESCRIPTIONS.get(feat, "")
                help_text = (
                    f"{desc} Observed dataset range: [{stats['min']:.4g}, {stats['max']:.4g}] "
                    f"(mean: {stats['mean']:.4g})."
                )
                with cols[idx % 3]:
                    st.number_input(
                        label=feat,
                        value=st.session_state.get(f"single_input_{feat}"),
                        placeholder="Enter value",
                        format="%.6f",
                        step=None,
                        help=help_text,
                        key=f"single_input_{feat}",
                    )

    st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)
    submit_col1, submit_col2, _ = st.columns([2, 1.5, 2.5])
    with submit_col1:
        submitted = st.form_submit_button(
            "Analyze Date Fruit",
            type="primary",
            width="stretch",
        )

if submitted:
    raw_inputs = {feat: st.session_state.get(f"single_input_{feat}") for feat in FEATURE_COLUMNS}
    is_valid, errors, clean_df = validate_input(raw_inputs)

    if not is_valid or clean_df is None:
        missing_count = sum(1 for err in errors if err.startswith("Missing"))
        st.error(
            f"Cannot run prediction: {len(errors)} validation issue(s) detected "
            f"({missing_count} missing required input(s)). Please complete all 34 numerical fields."
        )
        with st.expander("View Validation Details", expanded=False):
            for err in errors:
                st.write(f"- {err}")
    else:
        with st.spinner("Standardizing 34 features and running PyTorch ANN inference..."):
            feature_payload = clean_df.iloc[0].to_dict()
            result = predict_single(feature_payload)
            st.session_state["last_single_result"] = result
            st.session_state["last_single_inputs"] = feature_payload
            generate_prediction_history(
                predicted_class=result["predicted_class"],
                confidence_pct=result["confidence_pct"],
                input_method="Single Form",
                notes="Individual 34-feature measurement",
            )
        st.success(
            f"Analysis complete. Predicted variety: {result['predicted_class']} "
            f"({result['confidence_pct']:.2f}% softmax probability)."
        )

if st.session_state.get("last_single_result") is not None:
    st.markdown("---")
    render_single_prediction_result(
        st.session_state["last_single_result"],
        st.session_state["last_single_inputs"],
    )
elif not submitted:
    st.markdown(
        """
        <div class="ds-empty-state" style="margin-top:1rem;">
            <div class="ds-empty-title">Ready for Individual Fruit Analysis</div>
            <p class="ds-empty-text">
                Provide all 34 numerical feature measurements above—or load a sample from the held-out test split—then select
                <strong>Analyze Date Fruit</strong> to compute class probabilities.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
