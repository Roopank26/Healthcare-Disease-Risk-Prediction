"""Data loading, validation and quality assessment utilities."""

from __future__ import annotations

import pandas as pd

from config import LOGGER, RAW_COLUMNS, RAW_DATA_PATH, TARGET_COLUMN


def load_raw_data(path: str = str(RAW_DATA_PATH)) -> pd.DataFrame:
    """Load the raw UCI heart-disease CSV into a DataFrame.

    The source file ships without a header and encodes missing values with the
    literal ``"?"`` placeholder.  We coerce every column to a numeric dtype
    (forcing ``"?"`` to ``NaN``) and attach the canonical column names.

    Args:
        path: Location of the raw dataset on disk.

    Returns:
        A :class:`pandas.DataFrame` with the UCI schema applied.
    """

    LOGGER.info("Loading raw dataset from %s", path)
    df = pd.read_csv(
        path,
        header=None,
        names=RAW_COLUMNS,
        na_values=["?"],
        dtype=str,
    )
    # Coerce numeric columns; "?" already became NaN through na_values.
    numeric_cols = [c for c in RAW_COLUMNS if c != "target"] + ["target"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Binarise the diagnosis: 0 = <50% diameter narrowing (no disease),
    # values 1-4 represent >50% narrowing (disease present).
    df[TARGET_COLUMN] = (df[TARGET_COLUMN] > 0).astype(int)

    LOGGER.info("Raw dataset shape: %s", df.shape)
    return df


def assess_data_quality(df: pd.DataFrame) -> dict:
    """Summarise the structural health of a DataFrame.

    Args:
        df: DataFrame to inspect.

    Returns:
        Dictionary with shape, dtypes, missing counts, duplicate counts and
        memory usage.
    """

    quality: dict = {
        "shape": df.shape,
        "columns": list(df.columns),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing_values": df.isna().sum().to_dict(),
        "missing_percentage": (df.isna().mean() * 100).round(2).to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
        "memory_usage_bytes": int(df.memory_usage(deep=True).sum()),
    }
    return quality


def print_data_overview(df: pd.DataFrame) -> None:
    """Log a readable overview of the supplied DataFrame."""

    LOGGER.info("=" * 60)
    LOGGER.info("DATASET OVERVIEW")
    LOGGER.info("=" * 60)
    LOGGER.info("Shape: rows=%d, columns=%d", *df.shape)
    LOGGER.info("Data types:\n%s", df.dtypes.to_string())
    missing = df.isna().sum()
    LOGGER.info(
        "Missing values total: %d", int(missing.sum())
    )
    LOGGER.info("Duplicate rows: %d", int(df.duplicated().sum()))
    LOGGER.info("Head:\n%s", df.head().to_string())
    LOGGER.info("=" * 60)


if __name__ == "__main__":
    raw = load_raw_data()
    print_data_overview(raw)
    print(assess_data_quality(raw))
