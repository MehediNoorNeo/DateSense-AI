"""Dataset loading and dataset summary utilities."""

from pathlib import Path
import pandas as pd
import streamlit as st

from utils.constants import DATA_CANDIDATE_PATHS, FEATURE_COLUMNS, TARGET_COLUMN


def resolve_dataset_path() -> Path:
    """Return the first existing path to DateFruit_Dataset.csv."""
    for candidate in DATA_CANDIDATE_PATHS:
        if candidate.exists():
            return candidate
    checked = ", ".join(str(p) for p in DATA_CANDIDATE_PATHS)
    raise FileNotFoundError(
        f"Original dataset 'DateFruit_Dataset.csv' could not be found. Checked: {checked}"
    )


@st.cache_data(show_spinner=False)
def load_dataset() -> pd.DataFrame:
    """Load the original Date Fruit dataset and verify required schema."""
    dataset_path = resolve_dataset_path()
    df = pd.read_csv(dataset_path)

    expected_columns = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing_cols = [col for col in expected_columns if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Dataset at '{dataset_path}' is missing expected columns: {missing_cols}"
        )

    # Preserve exact canonical column order
    return df[expected_columns].copy()


@st.cache_data(show_spinner=False)
def get_dataset_summary() -> dict:
    """Compute summary statistics from the loaded dataset."""
    df = load_dataset()
    class_counts = df[TARGET_COLUMN].value_counts()
    total_rows = len(df)

    distribution_df = pd.DataFrame(
        {
            "Variety": class_counts.index.tolist(),
            "Count": class_counts.values.tolist(),
            "Percentage": [round((c / total_rows) * 100, 2) for c in class_counts.values],
        }
    )

    return {
        "total_rows": total_rows,
        "total_features": len(FEATURE_COLUMNS),
        "num_classes": df[TARGET_COLUMN].nunique(),
        "missing_values": int(df.isnull().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "distribution_df": distribution_df,
        "dtypes_summary": df.dtypes.astype(str).value_counts().to_dict(),
    }


@st.cache_data(show_spinner=False)
def get_feature_ranges() -> dict[str, dict[str, float]]:
    """Return min, max, mean, and median statistics for each of the 34 features."""
    df = load_dataset()
    stats: dict[str, dict[str, float]] = {}
    for col in FEATURE_COLUMNS:
        series = df[col]
        stats[col] = {
            "min": float(series.min()),
            "max": float(series.max()),
            "mean": float(series.mean()),
            "median": float(series.median()),
            "std": float(series.std()),
        }
    return stats
