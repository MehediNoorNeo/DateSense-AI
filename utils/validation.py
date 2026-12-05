"""Strict input validation for single-record and batch CSV classification."""

from typing import Any
import numpy as np
import pandas as pd

from utils.constants import FEATURE_COLUMNS


def validate_input(
    feature_values: dict[str, Any],
) -> tuple[bool, list[str], pd.DataFrame | None]:
    """Validate all 34 required numerical features for single fruit classification."""
    errors: list[str] = []
    cleaned: dict[str, float] = {}

    for col in FEATURE_COLUMNS:
        raw_val = feature_values.get(col)
        if raw_val is None or (isinstance(raw_val, str) and raw_val.strip() == ""):
            errors.append(f"Missing required value for '{col}'.")
            continue

        try:
            num_val = float(raw_val)
        except (TypeError, ValueError):
            errors.append(f"Invalid non-numeric value for '{col}': {raw_val!r}.")
            continue

        if not np.isfinite(num_val):
            errors.append(f"Value for '{col}' must be finite (not NaN or Inf).")
            continue

        cleaned[col] = num_val

    if errors:
        return False, errors, None

    df = pd.DataFrame([cleaned], columns=FEATURE_COLUMNS)
    return True, [], df


def validate_batch_dataframe(df: pd.DataFrame) -> dict[str, Any]:
    """Validate an uploaded CSV DataFrame against the 34-feature schema before inference.

    Returns a detailed validation report dictionary without modifying or fabricating data.
    """
    report: dict[str, Any] = {
        "is_valid": False,
        "total_rows": int(len(df)),
        "total_columns": int(len(df.columns)),
        "missing_columns": [],
        "extra_columns": [],
        "missing_value_counts": {},
        "non_numeric_columns": [],
        "infinite_value_counts": {},
        "invalid_row_count": 0,
        "errors": [],
        "clean_features_df": None,
    }

    if df.empty:
        report["errors"].append("The uploaded CSV contains zero data rows.")
        return report

    # Check for duplicate column names
    if df.columns.duplicated().any():
        dup_cols = df.columns[df.columns.duplicated()].unique().tolist()
        report["errors"].append(f"Duplicate column names detected: {dup_cols}")
        return report

    missing_columns = [col for col in FEATURE_COLUMNS if col not in df.columns]
    extra_columns = [col for col in df.columns if col not in FEATURE_COLUMNS]
    report["missing_columns"] = missing_columns
    report["extra_columns"] = extra_columns

    if missing_columns:
        report["errors"].append(
            f"Missing {len(missing_columns)} required feature column(s): "
            f"{', '.join(missing_columns[:10])}"
            + (" ..." if len(missing_columns) > 10 else "")
        )
        return report

    feature_subset = df[FEATURE_COLUMNS].copy()
    invalid_row_mask = pd.Series(False, index=feature_subset.index)

    for col in FEATURE_COLUMNS:
        series = feature_subset[col]
        raw_null_mask = series.isna()
        if raw_null_mask.any():
            count = int(raw_null_mask.sum())
            report["missing_value_counts"][col] = count
            invalid_row_mask |= raw_null_mask

        # Attempt numeric conversion to detect non-numeric text values
        numeric_series = pd.to_numeric(series, errors="coerce")
        coerced_nan_mask = numeric_series.isna() & (~raw_null_mask)
        if coerced_nan_mask.any():
            report["non_numeric_columns"].append(col)
            invalid_row_mask |= coerced_nan_mask

        finite_vals = numeric_series.dropna()
        inf_mask_vals = ~np.isfinite(finite_vals.to_numpy(dtype=float))
        if inf_mask_vals.any():
            inf_count = int(inf_mask_vals.sum())
            report["infinite_value_counts"][col] = inf_count
            col_inf_mask = numeric_series.apply(
                lambda v: pd.notna(v) and not np.isfinite(float(v))
            )
            invalid_row_mask |= col_inf_mask

        feature_subset[col] = numeric_series

    report["invalid_row_count"] = int(invalid_row_mask.sum())

    if report["missing_value_counts"]:
        total_missing = sum(report["missing_value_counts"].values())
        report["errors"].append(
            f"Detected {total_missing} missing value(s) across {len(report['missing_value_counts'])} required column(s)."
        )

    if report["non_numeric_columns"]:
        report["errors"].append(
            f"Detected non-numeric values in column(s): {', '.join(report['non_numeric_columns'])}."
        )

    if report["infinite_value_counts"]:
        total_inf = sum(report["infinite_value_counts"].values())
        report["errors"].append(
            f"Detected {total_inf} infinite (+/-inf) value(s) across {len(report['infinite_value_counts'])} column(s)."
        )

    if not report["errors"]:
        report["is_valid"] = True
        report["clean_features_df"] = feature_subset.astype(float)

    return report
