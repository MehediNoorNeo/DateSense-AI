"""Page 3: Batch Fruit Classification."""

import pandas as pd
import streamlit as st

from components.charts import create_batch_distribution_chart
from components.header import render_page_header
from components.metric_cards import render_kpi_cards
from utils.constants import FEATURE_COLUMNS
from utils.helpers import generate_prediction_history, get_sample_csv_template
from utils.model_loader import load_model
from utils.prediction import predict_batch
from utils.preprocessing import load_preprocessor
from utils.validation import validate_batch_dataframe


render_page_header(
    title="Batch Fruit Classification",
    subtitle="Classify multiple date fruit records using a structured CSV dataset.",
    badge="Batch CSV Inference",
)

try:
    load_model()
    load_preprocessor()
except Exception as exc:
    st.error(
        "Model or preprocessing reconstruction failed. Batch inference is unavailable until resolved. "
        f"Details: {exc}"
    )
    st.stop()

# Template download & upload guidance
col_guide, col_template = st.columns([3, 1.3], vertical_alignment="center")
with col_guide:
    st.markdown(
        """
        <div class="ds-card" style="margin-bottom:0;">
            <div class="ds-section-title">CSV Input Specification</div>
            <div class="ds-section-desc" style="margin-bottom:0;">
                Upload a CSV containing all 34 required numerical features. A <code>Class</code> column is
                not required for inference, and unrelated extra columns are safely ignored when all 34
                features pass validation. Features are transformed strictly using the original training
                <code>StandardScaler</code>.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with col_template:
    st.download_button(
        label="Download CSV Template (34 Features)",
        data=get_sample_csv_template(),
        file_name="datesense_batch_template.csv",
        mime="text/csv",
        width="stretch",
    )

st.markdown("<div style='height:0.85rem;'></div>", unsafe_allow_html=True)

uploaded_file = st.file_uploader(
    "Upload Date Fruit CSV File",
    type=["csv"],
    help="Select a UTF-8 CSV file with the 34 required numerical feature columns.",
)

if uploaded_file is None:
    st.markdown(
        """
        <div class="ds-empty-state">
            <div class="ds-empty-title">No CSV Dataset Uploaded</div>
            <p class="ds-empty-text">
                Download the 34-column CSV template above or upload an existing dataset to validate schema integrity
                and run batch ANN inference.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.stop()

try:
    uploaded_df = pd.read_csv(uploaded_file)
except Exception as exc:
    st.error(f"Could not parse the uploaded CSV file. Details: {exc}")
    st.stop()

validation_report = validate_batch_dataframe(uploaded_df)

# Display Validation Report before prediction
st.markdown("### Pre-Inference Validation Report")
v_col1, v_col2, v_col3, v_col4 = st.columns(4, gap="medium")
with v_col1:
    st.metric("Uploaded Rows", f"{validation_report['total_rows']:,}")
with v_col2:
    st.metric("Uploaded Columns", f"{validation_report['total_columns']}")
with v_col3:
    missing_cols_count = len(validation_report["missing_columns"])
    st.metric("Missing Required Columns", f"{missing_cols_count}")
with v_col4:
    st.metric("Invalid Rows", f"{validation_report['invalid_row_count']:,}")

if validation_report["extra_columns"]:
    st.info(
        "Unrelated extra column(s) detected and safely ignored during inference: "
        f"`{', '.join(validation_report['extra_columns'])}`"
    )

if not validation_report["is_valid"]:
    st.error("Validation failed. Inference was halted to avoid producing invalid or fabricated predictions.")
    for err in validation_report["errors"]:
        st.write(f"- {err}")

    if validation_report["missing_columns"]:
        with st.expander("Missing Required Columns", expanded=True):
            st.write(validation_report["missing_columns"])
    if validation_report["missing_value_counts"]:
        with st.expander("Columns with Missing Values", expanded=True):
            st.json(validation_report["missing_value_counts"])
    if validation_report["non_numeric_columns"]:
        with st.expander("Columns with Non-Numeric Values", expanded=True):
            st.write(validation_report["non_numeric_columns"])
    if validation_report["infinite_value_counts"]:
        with st.expander("Columns with Infinite Values", expanded=True):
            st.json(validation_report["infinite_value_counts"])
    st.stop()

st.success(
    f"Validation passed: all {len(FEATURE_COLUMNS)} required numerical features are present and finite across "
    f"{validation_report['total_rows']:,} record(s)."
)

run_batch = st.button("Run Batch Classification", type="primary")
batch_cache_key = f"batch_result_{uploaded_file.name}_{uploaded_file.size}_{validation_report['total_rows']}"

if run_batch:
    with st.spinner("Standardizing batch features and running PyTorch inference..."):
        clean_df = validation_report["clean_features_df"]
        results_df = predict_batch(clean_df)
        st.session_state[batch_cache_key] = results_df

        # Record batch predictions in session history (cap individual entries at 200 to keep UI responsive)
        max_logged = min(len(results_df), 200)
        for row_idx in range(max_logged):
            row = results_df.iloc[row_idx]
            generate_prediction_history(
                predicted_class=str(row["Predicted Class"]),
                confidence_pct=float(row["Confidence"]),
                input_method=f"Batch CSV ({uploaded_file.name})",
                notes=f"Record #{int(row['Record ID'])}",
            )

results_df = st.session_state.get(batch_cache_key)
if results_df is not None:
    st.markdown("---")
    st.markdown("### Batch Classification Results")

    avg_conf = float(results_df["Confidence"].mean())
    top_variety = str(results_df["Predicted Class"].mode().iloc[0])

    render_kpi_cards(
        [
            {
                "label": "Total Uploaded Records",
                "value": f"{validation_report['total_rows']:,}",
                "caption": "Rows read from CSV",
            },
            {
                "label": "Successfully Classified",
                "value": f"{len(results_df):,}",
                "caption": "100% of validated records",
            },
            {
                "label": "Average Confidence",
                "value": f"{avg_conf:.2f}%",
                "caption": "Mean top-class softmax probability",
                "accent": "gold",
            },
            {
                "label": "Most Frequent Prediction",
                "value": top_variety,
                "caption": "Dominant variety in uploaded batch",
                "accent": "gold",
            },
        ]
    )

    st.markdown("<div style='height:0.75rem;'></div>", unsafe_allow_html=True)
    fig_batch = create_batch_distribution_chart(results_df)
    st.plotly_chart(fig_batch, width="stretch")

    st.markdown("#### Detailed Prediction Table")
    st.caption(
        "Confidence and class probabilities represent softmax probabilities (%) from the ANN logits."
    )
    st.dataframe(
        results_df,
        hide_index=True,
        width="stretch",
        column_config={
            "Confidence": st.column_config.NumberColumn("Confidence (%)", format="%.2f%%"),
        },
    )

    csv_output = results_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Completed Predictions (CSV)",
        data=csv_output,
        file_name=f"datesense_batch_predictions_{uploaded_file.name}",
        mime="text/csv",
        type="primary",
    )
