"""Model evaluation: metrics, classification report and feature importance."""

from __future__ import annotations

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import cross_val_score

from config import CV_FOLDS, LOGGER, RANDOM_STATE
from preprocessing import get_feature_names


def evaluate_model(pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """Compute a full metric suite for a fitted pipeline on a test set."""

    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    metrics = {
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred), 4),
        "recall": round(recall_score(y_test, y_pred), 4),
        "f1_score": round(f1_score(y_test, y_pred), 4),
        "roc_auc": round(roc_auc_score(y_test, y_proba), 4),
    }
    report = classification_report(y_test, y_pred, output_dict=True)
    LOGGER.info("Test metrics: %s", metrics)
    return {
        "metrics": metrics,
        "y_pred": y_pred,
        "y_proba": y_proba,
        "classification_report": report,
    }


def cross_validate(pipeline, X: pd.DataFrame, y: pd.Series) -> dict:
    """Return stratified cross-validation scores (ROC-AUC and accuracy)."""

    from joblib import parallel_backend

    cv = StratifiedKFoldSafe()
    with parallel_backend("threading"):
        auc = cross_val_score(pipeline, X, y, cv=cv, scoring="roc_auc", n_jobs=-1)
        acc = cross_val_score(pipeline, X, y, cv=cv, scoring="accuracy", n_jobs=-1)
    return {
        "cv_roc_auc_mean": float(round(auc.mean(), 4)),
        "cv_roc_auc_std": float(round(auc.std(), 4)),
        "cv_accuracy_mean": float(round(acc.mean(), 4)),
        "cv_accuracy_std": float(round(acc.std(), 4)),
    }


def StratifiedKFoldSafe():
    from sklearn.model_selection import StratifiedKFold

    return StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)


def extract_feature_importance(pipeline, X_sample: pd.DataFrame) -> pd.DataFrame:
    """Recover per-feature importance from the fitted final estimator.

    For tree/ensemble models ``feature_importances_`` is used (signed positive).
    For linear models the signed coefficient magnitude is used (positive vs
    negative contribution is preserved).
    """

    pre = pipeline.named_steps["pre"]
    clf = pipeline.named_steps["clf"]
    feature_names = get_feature_names(pre)

    if hasattr(clf, "feature_importances_"):
        values = clf.feature_importances_
    elif hasattr(clf, "coef_"):
        coef = clf.coef_.ravel()
        # OneHot-encoded features share a coefficient; aggregate by absolute max.
        import numpy as np

        values = np.abs(coef)
        signed = coef
        df = pd.DataFrame(
            {"feature": feature_names, "importance": signed if len(signed) == len(feature_names) else values}
        )
        df["importance"] = df["importance"].astype(float)
        total = df["importance"].abs().sum() or 1.0
        df["importance"] = df["importance"] / total
        return df.sort_values("importance", key=abs, ascending=False).reset_index(drop=True)
    else:
        values = None

    if values is None or len(values) != len(feature_names):
        # Fallback: rank features by model permutation-equivalent default.
        feature_names = list(X_sample.columns)
        values = [0.0] * len(feature_names)

    df = pd.DataFrame({"feature": feature_names, "importance": values})
    df["importance"] = pd.to_numeric(df["importance"], errors="coerce").fillna(0.0)
    total = df["importance"].abs().sum() or 1.0
    df["importance"] = df["importance"] / total
    return df.sort_values("importance", ascending=False).reset_index(drop=True)
