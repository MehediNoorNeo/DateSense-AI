"""Deterministic preprocessing reconstruction from DateFruit_Dataset.csv."""

from dataclasses import dataclass
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from utils.constants import FEATURE_COLUMNS, MODEL_SPEC, TARGET_COLUMN
from utils.data_loader import load_dataset


@dataclass
class PreprocessorBundle:
    """Container for deterministically reconstructed preprocessing artifacts."""

    scaler: StandardScaler
    label_encoder: LabelEncoder
    feature_columns: list[str]
    class_names: list[str]
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: np.ndarray
    y_test: np.ndarray


@st.cache_resource(show_spinner=False)
def load_preprocessor() -> PreprocessorBundle:
    """Reconstruct LabelEncoder and StandardScaler strictly from the original training split.

    Steps mirror ANN_classifier.ipynb:
    1. Load DateFruit_Dataset.csv in canonical column order.
    2. Fit LabelEncoder on original Class labels.
    3. Split 80/20 with random_state=42.
    4. Fit StandardScaler exclusively on X_train.
    """
    df = load_dataset()
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].copy()

    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_encoded,
        test_size=MODEL_SPEC["test_size"],
        random_state=MODEL_SPEC["random_state"],
    )

    scaler = StandardScaler()
    scaler.fit(X_train)

    return PreprocessorBundle(
        scaler=scaler,
        label_encoder=label_encoder,
        feature_columns=list(FEATURE_COLUMNS),
        class_names=label_encoder.classes_.tolist(),
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
    )


def preprocess_features(
    features_df: pd.DataFrame,
    scaler: StandardScaler | None = None,
) -> np.ndarray:
    """Order columns identically to training data and transform with the training StandardScaler."""
    missing = [col for col in FEATURE_COLUMNS if col not in features_df.columns]
    if missing:
        raise ValueError(f"Missing required features for preprocessing: {missing}")

    if scaler is None:
        scaler = load_preprocessor().scaler

    ordered_df = features_df[FEATURE_COLUMNS].astype(float)
    return scaler.transform(ordered_df)
