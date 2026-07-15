"""Feature engineering: domain-driven derived features for the heart dataset."""

from __future__ import annotations

import pandas as pd

from config import CATEGORICAL_COLUMNS, LOGGER, NUMERIC_COLUMNS


def engineer_features(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Create derived features and return the enriched frame plus column lists.

    Engineered features:
        * ``age_group``   - coarse age band (categorical)
        * ``hr_age_ratio`` - maximum heart rate normalised by age (numeric)
        * ``chol_hr_ratio`` - cholesterol to max-heart-rate ratio (numeric)
        * ``bp_chol_ratio`` - blood-pressure to cholesterol ratio (numeric)

    Args:
        df: Cleaned DataFrame.

    Returns:
        Tuple of (engineered DataFrame, numeric columns, categorical columns).
    """

    working = df.copy()

    # Age banding.
    bins = [0, 40, 50, 60, 70, 200]
    labels = ["<40", "40-50", "50-60", "60-70", ">70"]
    working["age_group"] = pd.cut(working["age"], bins=bins, labels=labels)

    # Rate / ratio features that capture physiological trade-offs.
    working["hr_age_ratio"] = working["thalach"] / working["age"]
    working["chol_hr_ratio"] = working["chol"] / working["thalach"]
    working["bp_chol_ratio"] = working["trestbps"] / working["chol"]

    numeric_cols = list(NUMERIC_COLUMNS) + [
        "hr_age_ratio",
        "chol_hr_ratio",
        "bp_chol_ratio",
    ]
    categorical_cols = list(CATEGORICAL_COLUMNS) + ["age_group"]

    LOGGER.info(
        "Feature engineering complete. Added: age_group, hr_age_ratio, "
        "chol_hr_ratio, bp_chol_ratio"
    )
    return working, numeric_cols, categorical_cols
