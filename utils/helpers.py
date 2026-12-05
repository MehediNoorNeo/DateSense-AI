"""Session state helpers, CSV export formatters, and result interpretation utilities."""

from datetime import datetime
from typing import Any
import pandas as pd
import streamlit as st

from utils.constants import FEATURE_COLUMNS


def init_session_state() -> None:
    """Initialize required session state keys safely."""
    if "prediction_history" not in st.session_state:
        st.session_state["prediction_history"] = []
    if "prediction_counter" not in st.session_state:
        st.session_state["prediction_counter"] = 0
    if "last_single_result" not in st.session_state:
        st.session_state["last_single_result"] = None
    if "last_single_inputs" not in st.session_state:
        st.session_state["last_single_inputs"] = None


def generate_prediction_history(
    predicted_class: str,
    confidence_pct: float,
    input_method: str,
    notes: str = "",
) -> dict[str, Any]:
    """Create and append a session-scoped prediction history record."""
    init_session_state()
    st.session_state["prediction_counter"] += 1
    pred_id = f"DS-{st.session_state['prediction_counter']:04d}"
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    record = {
        "Prediction ID": pred_id,
        "Timestamp": timestamp,
        "Input Method": input_method,
        "Predicted Class": predicted_class,
        "Confidence (%)": round(float(confidence_pct), 2),
        "Notes": notes,
    }
    st.session_state["prediction_history"].insert(0, record)
    return record


def get_prediction_history_df() -> pd.DataFrame:
    """Return session prediction history as a structured DataFrame."""
    init_session_state()
    history = st.session_state["prediction_history"]
    if not history:
        return pd.DataFrame(
            columns=[
                "Prediction ID",
                "Timestamp",
                "Input Method",
                "Predicted Class",
                "Confidence (%)",
                "Notes",
            ]
        )
    return pd.DataFrame(history)


def clear_prediction_history() -> None:
    """Reset the session prediction history."""
    st.session_state["prediction_history"] = []


def get_sample_csv_template() -> bytes:
    """Return a UTF-8 CSV template containing the exact 34 required feature headers."""
    template_df = pd.DataFrame(columns=FEATURE_COLUMNS)
    return template_df.to_csv(index=False).encode("utf-8")


def format_single_result_csv(
    result: dict[str, Any],
    input_features: dict[str, float],
) -> bytes:
    """Serialize a single fruit classification result and its 34 input features to CSV."""
    row: dict[str, Any] = {
        "Predicted Class": result["predicted_class"],
        "Confidence (%)": round(result["confidence_pct"], 4),
    }
    for cls_name, prob_pct in result["probabilities_pct"].items():
        row[f"Probability_{cls_name} (%)"] = round(prob_pct, 4)
    for col in FEATURE_COLUMNS:
        row[col] = input_features.get(col)

    return pd.DataFrame([row]).to_csv(index=False).encode("utf-8")


def interpret_prediction(result: dict[str, Any]) -> str:
    """Provide a concise, grounded interpretation of the softmax probability output."""
    top_3 = result["top_3"]
    top_cls, top_prob = top_3[0]
    second_cls, second_prob = top_3[1]
    margin = top_prob - second_prob

    if top_prob >= 90.0:
        certainty_desc = (
            f"The ANN assigns a strongly concentrated softmax probability ({top_prob:.2f}%) "
            f"to **{top_cls}**, with a {margin:.2f} percentage-point margin over **{second_cls}** ({second_prob:.2f}%)."
        )
    elif top_prob >= 70.0:
        certainty_desc = (
            f"The model favors **{top_cls}** ({top_prob:.2f}%) with a moderate {margin:.2f} "
            f"percentage-point lead over **{second_cls}** ({second_prob:.2f}%)."
        )
    else:
        certainty_desc = (
            f"Probability mass is split across multiple varieties: **{top_cls}** leads at {top_prob:.2f}%, "
            f"followed closely by **{second_cls}** at {second_prob:.2f}% (margin: {margin:.2f} pp). "
            "Verify morphological and color measurements or inspect overlapping cultivars."
        )

    return (
        f"{certainty_desc} Note that softmax confidence reflects the model's relative "
        "logit preference under the training feature distribution rather than a calibrated guarantee of correctness."
    )
