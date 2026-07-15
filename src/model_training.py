"""Model training, hyper-parameter tuning and model comparison."""

from __future__ import annotations

import joblib
import pandas as pd
from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from config import CV_FOLDS, LOGGER, RANDOM_STATE, TARGET_COLUMN

try:  # XGBoost is optional but preferred when available.
    from xgboost import XGBClassifier

    _HAS_XGB = True
except Exception:  # pragma: no cover - xgboost not installed
    _HAS_XGB = False


def _build_candidates(numeric_columns: list[str], categorical_columns: list[str]) -> list:
    """Construct (name, pipeline, param_grid) tuples for every candidate model."""

    from preprocessing import build_preprocessor

    pre = build_preprocessor(numeric_columns, categorical_columns)
    candidates = [
        (
            "Logistic Regression",
            LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
            {
                "clf__C": [0.1, 1.0, 10.0],
                "clf__class_weight": [None, "balanced"],
            },
        ),
        (
            "Decision Tree",
            DecisionTreeClassifier(random_state=RANDOM_STATE),
            {
                "clf__max_depth": [None, 5, 10, 15],
                "clf__min_samples_split": [2, 5, 10],
            },
        ),
        (
            "Random Forest",
            RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
            {
                "clf__n_estimators": [100, 200],
                "clf__max_depth": [None, 10, 20],
                "clf__min_samples_leaf": [1, 2],
            },
        ),
        (
            "Gradient Boosting",
            GradientBoostingClassifier(random_state=RANDOM_STATE),
            {
                "clf__n_estimators": [100, 200],
                "clf__learning_rate": [0.05, 0.1],
                "clf__max_depth": [3, 5],
            },
        ),
        (
            "SVM",
            SVC(probability=True, random_state=RANDOM_STATE),
            {
                "clf__C": [0.1, 1.0, 10.0],
                "clf__kernel": ["rbf", "linear"],
                "clf__class_weight": [None, "balanced"],
            },
        ),
        (
            "KNN",
            KNeighborsClassifier(),
            {
                "clf__n_neighbors": [5, 7, 9, 11],
                "clf__weights": ["uniform", "distance"],
            },
        ),
        (
            "Naive Bayes",
            GaussianNB(),
            {"clf__var_smoothing": [1e-9, 1e-8, 1e-7]},
        ),
    ]

    if _HAS_XGB:
        candidates.append(
            (
                "XGBoost",
                XGBClassifier(
                    random_state=RANDOM_STATE,
                    eval_metric="logloss",
                ),
                {
                    "clf__n_estimators": [100, 200],
                    "clf__learning_rate": [0.05, 0.1],
                    "clf__max_depth": [3, 5],
                },
            )
        )

    pipelines = []
    for name, clf, grid in candidates:
        pipe = Pipeline([("pre", pre), ("clf", clf)])
        pipelines.append((name, pipe, grid))
    return pipelines


def train_and_compare(
    X: pd.DataFrame,
    y: pd.Series,
    numeric_columns: list[str],
    categorical_columns: list[str],
) -> tuple[pd.DataFrame, object, str]:
    """Train every candidate model with GridSearchCV and pick the best.

    Args:
        X: Feature matrix (raw, pre-transformation).
        y: Binary target series.
        numeric_columns: Numeric feature names.
        categorical_columns: Categorical feature names.

    Returns:
        Tuple of (comparison DataFrame, best fitted pipeline, best model name).
    """

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    candidates = _build_candidates(numeric_columns, categorical_columns)

    results = []
    best_score, best_pipe, best_name = -1.0, None, ""
    for name, pipe, grid in candidates:
        LOGGER.info("Training %s ...", name)
        search = GridSearchCV(
            pipe,
            grid,
            scoring="roc_auc",
            cv=cv,
            n_jobs=-1,
            refit=True,
        )
        with joblib.parallel_backend("threading"):
            search.fit(X, y)
        results.append(
            {
                "model": name,
                "best_cv_roc_auc": round(search.best_score_, 4),
                "best_params": search.best_params_,
            }
        )
        if search.best_score_ > best_score:
            best_score, best_pipe, best_name = search.best_score_, search.best_estimator_, name

    comparison = (
        pd.DataFrame(results)
        .sort_values("best_cv_roc_auc", ascending=False)
        .reset_index(drop=True)
    )
    LOGGER.info("Best model: %s (CV ROC-AUC=%.4f)", best_name, best_score)
    return comparison, best_pipe, best_name
