"""PyTorch ANN inference, probability calculation, and test-split evaluation utilities."""

from typing import Any
import numpy as np
import pandas as pd
import torch
import streamlit as st
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from utils.constants import FEATURE_COLUMNS
from utils.model_loader import load_model
from utils.preprocessing import load_preprocessor, preprocess_features


def calculate_probabilities(logits: torch.Tensor) -> np.ndarray:
    """Apply softmax along the class dimension to convert raw logits into probabilities."""
    probs = torch.softmax(logits, dim=-1)
    return probs.detach().cpu().numpy()


def predict_single(feature_values: dict[str, float]) -> dict[str, Any]:
    """Run deterministic preprocessing and PyTorch inference for a single date fruit sample."""
    model, device = load_model()
    preprocessor = load_preprocessor()

    input_df = pd.DataFrame([feature_values], columns=FEATURE_COLUMNS).astype(float)
    scaled_array = preprocess_features(input_df, scaler=preprocessor.scaler)

    input_tensor = torch.tensor(scaled_array, dtype=torch.float32, device=device)
    model.eval()
    with torch.inference_mode():
        logits = model(input_tensor)
        probs = calculate_probabilities(logits)[0]
        pred_idx = int(torch.argmax(logits, dim=-1).item())

    class_names = preprocessor.class_names
    predicted_class = str(preprocessor.label_encoder.inverse_transform([pred_idx])[0])
    confidence_pct = float(probs[pred_idx] * 100.0)

    probabilities = {
        cls: float(prob * 100.0) for cls, prob in zip(class_names, probs)
    }
    sorted_probs = sorted(probabilities.items(), key=lambda item: item[1], reverse=True)

    return {
        "predicted_class": predicted_class,
        "confidence_pct": confidence_pct,
        "probabilities_pct": probabilities,
        "probabilities_raw": {cls: float(prob) for cls, prob in zip(class_names, probs)},
        "sorted_probabilities_pct": sorted_probs,
        "top_3": sorted_probs[:3],
        "logits": logits.detach().cpu().numpy()[0].tolist(),
    }


def predict_batch(features_df: pd.DataFrame, batch_size: int = 256) -> pd.DataFrame:
    """Run efficient batched PyTorch inference on a validated 34-feature DataFrame."""
    model, device = load_model()
    preprocessor = load_preprocessor()

    scaled_array = preprocess_features(features_df, scaler=preprocessor.scaler)
    num_records = len(scaled_array)

    all_probs: list[np.ndarray] = []
    all_preds: list[np.ndarray] = []

    model.eval()
    with torch.inference_mode():
        for start in range(0, num_records, batch_size):
            end = min(start + batch_size, num_records)
            batch_tensor = torch.tensor(
                scaled_array[start:end], dtype=torch.float32, device=device
            )
            logits = model(batch_tensor)
            probs = calculate_probabilities(logits)
            preds = torch.argmax(logits, dim=-1).detach().cpu().numpy()
            all_probs.append(probs)
            all_preds.append(preds)

    probs_matrix = np.vstack(all_probs)
    pred_indices = np.concatenate(all_preds)
    pred_labels = preprocessor.label_encoder.inverse_transform(pred_indices)
    confidences = probs_matrix[np.arange(num_records), pred_indices] * 100.0

    results = pd.DataFrame(
        {
            "Record ID": np.arange(1, num_records + 1),
            "Predicted Class": pred_labels,
            "Confidence": np.round(confidences, 2),
        }
    )

    for idx, cls_name in enumerate(preprocessor.class_names):
        results[f"Probability_{cls_name}"] = np.round(probs_matrix[:, idx] * 100.0, 4)

    return results


@st.cache_data(show_spinner=False)
def evaluate_model_on_original_splits() -> dict[str, Any]:
    """Evaluate the loaded ANN model on the exact reconstructed train/test splits."""
    model, device = load_model()
    preprocessor = load_preprocessor()

    X_train_scaled = preprocessor.scaler.transform(preprocessor.X_train)
    X_test_scaled = preprocessor.scaler.transform(preprocessor.X_test)

    model.eval()
    with torch.inference_mode():
        train_logits = model(
            torch.tensor(X_train_scaled, dtype=torch.float32, device=device)
        )
        test_logits = model(
            torch.tensor(X_test_scaled, dtype=torch.float32, device=device)
        )
        train_preds = torch.argmax(train_logits, dim=-1).detach().cpu().numpy()
        test_preds = torch.argmax(test_logits, dim=-1).detach().cpu().numpy()

    train_acc = float(accuracy_score(preprocessor.y_train, train_preds))
    test_acc = float(accuracy_score(preprocessor.y_test, test_preds))

    class_names = preprocessor.class_names
    cm = confusion_matrix(preprocessor.y_test, test_preds)
    report_dict = classification_report(
        preprocessor.y_test,
        test_preds,
        target_names=class_names,
        output_dict=True,
    )

    per_class_rows = []
    for cls_name in class_names:
        row = report_dict[cls_name]
        per_class_rows.append(
            {
                "Class": cls_name,
                "Precision": round(row["precision"], 2),
                "Recall": round(row["recall"], 2),
                "F1-score": round(row["f1-score"], 2),
                "Support": int(row["support"]),
            }
        )

    return {
        "train_accuracy": train_acc,
        "test_accuracy": test_acc,
        "train_accuracy_pct": round(train_acc * 100.0, 2),
        "test_accuracy_pct": round(test_acc * 100.0, 2),
        "accuracy_gap_pct": round((train_acc - test_acc) * 100.0, 2),
        "train_samples": int(len(preprocessor.y_train)),
        "test_samples": int(len(preprocessor.y_test)),
        "class_names": class_names,
        "confusion_matrix": cm.tolist(),
        "classification_report_df": pd.DataFrame(per_class_rows),
        "overall_accuracy_rounded": round(report_dict["accuracy"], 2),
        "macro_avg": {
            "precision": round(report_dict["macro avg"]["precision"], 2),
            "recall": round(report_dict["macro avg"]["recall"], 2),
            "f1_score": round(report_dict["macro avg"]["f1-score"], 2),
            "support": int(report_dict["macro avg"]["support"]),
        },
        "weighted_avg": {
            "precision": round(report_dict["weighted avg"]["precision"], 2),
            "recall": round(report_dict["weighted avg"]["recall"], 2),
            "f1_score": round(report_dict["weighted avg"]["f1-score"], 2),
            "support": int(report_dict["weighted avg"]["support"]),
        },
    }
