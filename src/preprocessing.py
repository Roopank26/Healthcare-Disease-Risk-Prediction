"""Data cleaning, outlier handling, encoding and scaling utilities.

The module exposes two complementary responsibilities:

1. ``clean_data`` produces a tidy, analysis-ready DataFrame (missing values
   imputed, duplicates dropped, outliers treated) that is persisted to disk as
   ``cleaned_dataset.csv``.
2. ``build_preprocessor`` builds a leakage-safe scikit-learn ``ColumnTransformer``
   used inside the modelling pipeline so that resampling (cross-validation)
   never leaks information from the test fold into the training fold.
"""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import (
    CATEGORICAL_COLUMNS,
    LOGGER,
    NUMERIC_COLUMNS,
    TARGET_COLUMN,
)

NUMERIC_FOR_OUTLIERS = [c for c in NUMERIC_COLUMNS if c != TARGET_COLUMN]


def _cap_outliers_iqr(series: pd.Series) -> pd.Series:
    """Winsorise a numeric series at the 1.5 * IQR fences (in place copy)."""

    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    return series.clip(lower, upper)


def detect_outliers(df: pd.DataFrame) -> dict:
    """Return IQR- and Z-score-based outlier counts for numeric features."""

    report: dict = {}
    for col in NUMERIC_FOR_OUTLIERS:
        if col not in df.columns or df[col].isna().all():
            continue
        s = df[col].dropna()
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        iqr_mask = (s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)
        z = (s - s.mean()) / s.std(ddof=0)
        z_mask = z.abs() > 3
        report[col] = {
            "iqr_outliers": int(iqr_mask.sum()),
            "zscore_outliers": int(z_mask.sum()),
        }
    return report


def clean_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Clean the raw DataFrame and return it with a data-quality report.

    Steps performed: duplicate removal, median/mode imputation for missing
    values and IQR winsorisation of numeric features.

    Args:
        df: Raw DataFrame produced by :func:`load_data.load_raw_data`.

    Returns:
        Tuple of the cleaned DataFrame and a dictionary describing the cleaning
        operations that were applied.
    """

    report: dict = {"initial_shape": df.shape}
    working = df.copy()

    # 1. Remove exact duplicate rows.
    duplicates = int(working.duplicated().sum())
    working = working.drop_duplicates().reset_index(drop=True)
    report["duplicates_removed"] = duplicates

    # 2. Impute missing numeric values with the median.
    numeric_missing = working[NUMERIC_COLUMNS].isna().sum()
    for col in NUMERIC_COLUMNS:
        if working[col].isna().any():
            working[col] = working[col].fillna(working[col].median())

    # 3. Impute missing categorical values with the mode.
    categorical_missing = working[CATEGORICAL_COLUMNS].isna().sum()
    for col in CATEGORICAL_COLUMNS:
        if working[col].isna().any():
            working[col] = working[col].fillna(working[col].mode().iloc[0])
    report["numeric_missing_before"] = numeric_missing.to_dict()
    report["categorical_missing_before"] = categorical_missing.to_dict()
    report["missing_after"] = int(working.isna().sum().sum())

    # 4. Outlier detection + treatment (IQR winsorisation).
    outlier_report = detect_outliers(working)
    for col in NUMERIC_FOR_OUTLIERS:
        if col in working.columns:
            working[col] = _cap_outliers_iqr(working[col])
    report["outliers"] = outlier_report
    report["final_shape"] = working.shape

    LOGGER.info(
        "Cleaning complete: removed %d duplicates, %d remaining missing values.",
        duplicates,
        report["missing_after"],
    )
    return working, report


def build_preprocessor(
    numeric_columns: list[str] | None = None,
    categorical_columns: list[str] | None = None,
) -> ColumnTransformer:
    """Build a leakage-safe preprocessing column transformer.

    Numeric features are median-imputed and standardised.  Categorical features
    are imputed with the most-frequent value and one-hot encoded so that nominal
    categories are represented without imposing an artificial ordering.

    Args:
        numeric_columns: Numeric feature names (defaults to ``NUMERIC_COLUMNS``).
        categorical_columns: Categorical feature names (defaults to
            ``CATEGORICAL_COLUMNS``).
    """

    numeric_columns = numeric_columns or list(NUMERIC_COLUMNS)
    categorical_columns = categorical_columns or list(CATEGORICAL_COLUMNS)

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_columns),
            ("cat", categorical_pipeline, categorical_columns),
        ],
        remainder="passthrough",
    )
    return preprocessor


def get_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    """Recover the post-transformation feature names from a fitted transformer."""

    names: list[str] = []
    for name, trans, cols in preprocessor.transformers_:
        if name == "num":
            names.extend(list(cols))
        elif name == "cat":
            ohe = trans.named_steps["onehot"]
            names.extend(list(ohe.get_feature_names_out(cols)))
    return names
