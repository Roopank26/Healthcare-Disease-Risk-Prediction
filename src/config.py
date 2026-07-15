"""Configuration and shared utilities for the Healthcare Analytics project.

This module centralises every path, constant and helper used across the
pipeline so that the rest of the code base stays declarative and easy to
maintain.
"""

from __future__ import annotations

import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path

# Use the threading backend for joblib parallelism.  This avoids spawning
# loky worker processes (and their Windows resource-tracker clean-up noise)
# which keeps the console output clean for this small dataset.
os.environ.setdefault("JOBLIB_PARALLEL_BACKEND", "threading")

# ---------------------------------------------------------------------------
# Project layout
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATASET_DIR: Path = PROJECT_ROOT / "dataset"
MODELS_DIR: Path = PROJECT_ROOT / "models"
NOTEBOOKS_DIR: Path = PROJECT_ROOT / "notebooks"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
DASHBOARD_DIR: Path = PROJECT_ROOT / "dashboard"
SRC_DIR: Path = PROJECT_ROOT / "src"
FIGURES_DIR: Path = REPORTS_DIR / "figures"

RAW_DATA_PATH: Path = DATASET_DIR / "raw_dataset.csv"
CLEANED_DATA_PATH: Path = DATASET_DIR / "cleaned_dataset.csv"

MODEL_PATH: Path = MODELS_DIR / "trained_model.pkl"
SCALER_PATH: Path = MODELS_DIR / "scaler.pkl"
FEATURES_PATH: Path = MODELS_DIR / "features.json"
METRICS_PATH: Path = MODELS_DIR / "model_comparison.csv"

RANDOM_STATE: int = 42
TEST_SIZE: float = 0.2
CV_FOLDS: int = 5
TARGET_COLUMN: str = "target"

# ---------------------------------------------------------------------------
# UCI Heart Disease schema
# ---------------------------------------------------------------------------
# Source: https://archive.ics.uci.edu/ml/datasets/Heart+Disease
# The raw file (processed.cleveland.data) has no header.  The column order
# below follows the canonical UCI documentation.
RAW_COLUMNS: list[str] = [
    "age",        # age in years
    "sex",        # sex (1 = male; 0 = female)
    "cp",         # chest pain type (1-4)
    "trestbps",   # resting blood pressure (mm Hg)
    "chol",       # serum cholesterol (mg/dl)
    "fbs",        # fasting blood sugar > 120 mg/dl (1 = true; 0 = false)
    "restecg",    # resting ECG results (0,1,2)
    "thalach",    # maximum heart rate achieved
    "exang",      # exercise induced angina (1 = yes; 0 = no)
    "oldpeak",    # ST depression induced by exercise relative to rest
    "slope",      # slope of the peak exercise ST segment
    "ca",         # number of major vessels (0-3) coloured by fluoroscopy
    "thal",       # thalassemia (3 = normal; 6 = fixed; 7 = reversible)
    "target",     # diagnosis of heart disease (0 = <50% narrowing)
]

# Columns whose raw values may contain the literal "?" placeholder.
CATEGORICAL_COLUMNS: list[str] = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]
NUMERIC_COLUMNS: list[str] = ["age", "trestbps", "chol", "thalach", "oldpeak"]

# Human readable descriptions used by the dashboard and reports.
COLUMN_DESCRIPTIONS: dict[str, str] = {
    "age": "Age in years",
    "sex": "Sex (1 = male, 0 = female)",
    "cp": "Chest pain type (1-4)",
    "trestbps": "Resting blood pressure (mm Hg)",
    "chol": "Serum cholesterol (mg/dl)",
    "fbs": "Fasting blood sugar > 120 mg/dl",
    "restecg": "Resting ECG results",
    "thalach": "Maximum heart rate achieved",
    "exang": "Exercise induced angina",
    "oldpeak": "ST depression induced by exercise",
    "slope": "Slope of peak exercise ST segment",
    "ca": "Number of major vessels (0-3)",
    "thal": "Thalassemia type",
    "target": "Heart disease diagnosis (1 = disease)",
}


@dataclass
class ModelConfig:
    """Lightweight container describing a single candidate model."""

    name: str
    estimator: object
    param_grid: dict


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure a consistent stream logger used by the whole pipeline."""

    logger = logging.getLogger("healthcare_analytics")
    logger.setLevel(level)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(
            logging.Formatter(
                fmt="%(asctime)s | %(levelname)-7s | %(message)s",
                datefmt="%H:%M:%S",
            )
        )
        logger.addHandler(handler)
        logger.propagate = False
    return logger


def ensure_directories() -> None:
    """Create every required output directory if it does not yet exist."""

    for directory in (
        DATASET_DIR,
        MODELS_DIR,
        NOTEBOOKS_DIR,
        REPORTS_DIR,
        DASHBOARD_DIR,
        FIGURES_DIR,
        SRC_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


LOGGER = setup_logging()
