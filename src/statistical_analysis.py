"""Statistical analysis helpers: descriptive stats and association measures."""

from __future__ import annotations

import pandas as pd
from scipy import stats as scipy_stats

from config import LOGGER, NUMERIC_COLUMNS, TARGET_COLUMN


def compute_descriptive_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """Return a rich descriptive-statistics table for numeric features.

    Columns include count, mean, median, mode, std, variance, min, max,
    the 25/50/75 percentiles, range, coefficient of variation, skewness and
    kurtosis.
    """

    numeric_df = df[NUMERIC_COLUMNS].select_dtypes(include="number")
    desc = numeric_df.describe(percentiles=[0.25, 0.5, 0.75]).T
    desc["median"] = numeric_df.median()
    desc["mode"] = numeric_df.mode().iloc[0]
    desc["variance"] = numeric_df.var()
    desc["range"] = numeric_df.max() - numeric_df.min()
    desc["cv"] = numeric_df.std() / numeric_df.mean()
    desc["skewness"] = numeric_df.skew()
    desc["kurtosis"] = numeric_df.kurtosis()
    desc = desc.round(3)
    return desc


def compute_correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Pearson correlation matrix for the numeric features (incl. target)."""

    cols = [c for c in NUMERIC_COLUMNS + [TARGET_COLUMN] if c in df.columns]
    return df[cols].corr(method="pearson").round(3)


def compute_covariance_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Covariance matrix for the numeric features (incl. target)."""

    cols = [c for c in NUMERIC_COLUMNS + [TARGET_COLUMN] if c in df.columns]
    return df[cols].cov().round(3)


def correlation_with_target(df: pd.DataFrame) -> pd.DataFrame:
    """Rank numeric features by absolute Pearson correlation with the target."""

    corr = compute_correlation_matrix(df)[TARGET_COLUMN].drop(TARGET_COLUMN)
    result = pd.DataFrame(
        {
            "feature": corr.index,
            "correlation_with_target": corr.values,
            "abs_correlation": corr.abs().values,
        }
    ).sort_values("abs_correlation", ascending=False)
    return result.reset_index(drop=True)


def point_biserial_tests(df: pd.DataFrame) -> pd.DataFrame:
    """Run point-biserial correlation tests between numeric features and target.

    The point-biserial correlation is mathematically equivalent to the Pearson
    correlation when one variable is dichotomous, so we reuse Pearson here and
    report the associated p-value to flag statistical significance.
    """

    rows = []
    y = df[TARGET_COLUMN]
    for col in NUMERIC_COLUMNS:
        if col not in df.columns:
            continue
        x = df[col].dropna()
        yy = y.loc[x.index]
        r, p = scipy_stats.pearsonr(x, yy)
        rows.append({"feature": col, "point_biserial_r": round(r, 3), "p_value": round(p, 5)})
    result = pd.DataFrame(rows).sort_values("point_biserial_r", key=abs, ascending=False)
    return result.reset_index(drop=True)


def run_statistical_analysis(df: pd.DataFrame) -> dict:
    """Run the full statistical battery and return every artefact."""

    LOGGER.info("Running statistical analysis...")
    artefacts = {
        "descriptive": compute_descriptive_statistics(df),
        "correlation": compute_correlation_matrix(df),
        "covariance": compute_covariance_matrix(df),
        "target_correlation": correlation_with_target(df),
        "point_biserial": point_biserial_tests(df),
    }
    return artefacts
