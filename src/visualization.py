"""Professional matplotlib / seaborn visualisations.

Every figure is rendered with a consistent theme and persisted to the reports
``figures`` directory.  The module is intentionally stateless: each helper
receives the data it needs and returns the path of the saved artefact so the
pipeline can log and reuse them.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    accuracy_score,
    confusion_matrix,
)  # noqa: E402
from sklearn.model_selection import learning_curve  # noqa: E402

from config import FIGURES_DIR, LOGGER, NUMERIC_COLUMNS, TARGET_COLUMN  # noqa: E402

sns.set_theme(style="whitegrid")
PALETTE = "viridis"
ACCENT = "#2c7fb8"
POS_COLOR, NEG_COLOR = "#d95f02", "#1b9e77"

PAIRPLOT_FEATURES = ["age", "trestbps", "chol", "thalach", "oldpeak"]


def _save(fig: plt.Figure, name: str) -> str:
    """Persist a figure and close it to release memory."""

    path = FIGURES_DIR / name
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    LOGGER.info("Saved figure: %s", path.name)
    return str(path)


def plot_missing_heatmap(df: pd.DataFrame, name: str = "missing_values_heatmap.png") -> str:
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(df.isna(), cbar=False, yticklabels=False, cmap="viridis", ax=ax)
    ax.set_title("Missing Values Heatmap")
    ax.set_xlabel("Features")
    ax.set_ylabel("Records")
    return _save(fig, name)


def plot_distributions(df: pd.DataFrame, name: str = "distributions.png") -> str:
    cols = [c for c in NUMERIC_COLUMNS if c in df.columns]
    n = len(cols)
    fig, axes = plt.subplots(n, 2, figsize=(14, 4 * n))
    for i, col in enumerate(cols):
        sns.histplot(df[col].dropna(), kde=False, ax=axes[i, 0], color=ACCENT)
        axes[i, 0].set_title(f"Histogram - {col}")
        sns.kdeplot(df[col].dropna(), ax=axes[i, 1], fill=True, color=POS_COLOR)
        axes[i, 1].set_title(f"Distribution (KDE) - {col}")
    return _save(fig, name)


def plot_boxplots(df: pd.DataFrame, name: str = "boxplots.png") -> str:
    cols = [c for c in NUMERIC_COLUMNS if c in df.columns]
    n = len(cols)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 5))
    if n == 1:
        axes = [axes]
    for ax, col in zip(axes, cols):
        sns.boxplot(y=df[col].dropna(), ax=ax, color=ACCENT)
        ax.set_title(f"Boxplot - {col}")
    return _save(fig, name)


def plot_violin(df: pd.DataFrame, name: str = "violin_plot.png") -> str:
    cols = [c for c in NUMERIC_COLUMNS if c in df.columns]
    n = len(cols)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 5))
    if n == 1:
        axes = [axes]
    for ax, col in zip(axes, cols):
        sns.violinplot(
            data=df, x=TARGET_COLUMN, y=col, ax=ax, palette="muted"
        )
        ax.set_title(f"Violin - {col} by target")
    return _save(fig, name)


def plot_scatter(df: pd.DataFrame, name: str = "scatter_plot.png") -> str:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.scatterplot(
        data=df, x="age", y="thalach", hue=TARGET_COLUMN, ax=axes[0], palette="coolwarm"
    )
    axes[0].set_title("Age vs Max Heart Rate")
    sns.scatterplot(
        data=df,
        x="oldpeak",
        y="chol",
        hue=TARGET_COLUMN,
        ax=axes[1],
        palette="coolwarm",
    )
    axes[1].set_title("Oldpeak vs Cholesterol")
    return _save(fig, name)


def plot_pairplot(df: pd.DataFrame, name: str = "pair_plot.png") -> str:
    cols = [c for c in PAIRPLOT_FEATURES if c in df.columns] + [TARGET_COLUMN]
    subset = df[cols].dropna()
    g = sns.pairplot(subset, hue=TARGET_COLUMN, palette="coolwarm", diag_kind="kde")
    g.fig.suptitle("Pair Plot of Key Numeric Features", y=1.02)
    return _save(g.fig, name)


def plot_correlation_heatmap(corr: pd.DataFrame, name: str = "correlation_heatmap.png") -> str:
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Correlation Matrix")
    return _save(fig, name)


def plot_disease_distribution(df: pd.DataFrame, name: str = "disease_distribution.png") -> str:
    fig, ax = plt.subplots(figsize=(7, 5))
    order = sorted(df[TARGET_COLUMN].unique())
    sns.countplot(data=df, x=TARGET_COLUMN, ax=ax, palette="Set2", order=order)
    for p in ax.patches:
        ax.annotate(f"{int(p.get_height())}", (p.get_x() + p.get_width() / 2, p.get_height()),
                    ha="center", va="bottom")
    ax.set_title("Heart Disease Distribution (target)")
    ax.set_xlabel("Diagnosis (1 = disease present)")
    ax.set_ylabel("Patient count")
    return _save(fig, name)


def plot_demographics(df: pd.DataFrame, name: str = "demographics.png") -> str:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.histplot(data=df, x="age", hue=TARGET_COLUMN, multiple="stack",
                 ax=axes[0], palette="coolwarm")
    axes[0].set_title("Age Distribution by Diagnosis")
    sns.countplot(data=df, x="sex", hue=TARGET_COLUMN, ax=axes[1],
                  palette="coolwarm")
    axes[1].set_title("Sex Distribution by Diagnosis")
    axes[1].set_xlabel("Sex (1 = male, 0 = female)")
    return _save(fig, name)


def plot_feature_importance(
    importances: pd.DataFrame, name: str = "feature_importance.png"
) -> str:
    fig, ax = plt.subplots(figsize=(10, 7))
    data = importances.sort_values("importance")
    colors = [POS_COLOR if v > 0 else NEG_COLOR for v in data["importance"]]
    ax.barh(data["feature"], data["importance"], color=colors)
    ax.set_title("Model Feature Importance")
    ax.set_xlabel("Importance")
    return _save(fig, name)


def plot_roc(y_test, y_proba, name: str = "roc_curve.png") -> str:
    fig, ax = plt.subplots(figsize=(7, 6))
    RocCurveDisplay.from_predictions(y_test, y_proba, ax=ax)
    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.set_title("ROC Curve")
    return _save(fig, name)


def plot_confusion_matrix(
    y_test, y_pred, name: str = "confusion_matrix.png", labels=(0, 1)
) -> str:
    disp = ConfusionMatrixDisplay(confusion_matrix(y_test, y_pred, labels=labels))
    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(ax=ax, cmap="Blues", values_format="d")
    ax.set_title("Confusion Matrix")
    return _save(fig, name)


def plot_precision_recall(y_test, y_proba, name: str = "precision_recall_curve.png") -> str:
    fig, ax = plt.subplots(figsize=(7, 6))
    PrecisionRecallDisplay.from_predictions(y_test, y_proba, ax=ax)
    ax.set_title("Precision-Recall Curve")
    return _save(fig, name)


def plot_learning_curve(
    estimator, X, y, name: str = "learning_curve.png", cv: int = 5
) -> str:
    from joblib import parallel_backend

    with parallel_backend("threading"):
        train_sizes, train_scores, test_scores = learning_curve(
            estimator,
            X,
            y,
            cv=cv,
            scoring="accuracy",
            n_jobs=-1,
            train_sizes=np.linspace(0.1, 1.0, 10),
        )
    train_mean, train_std = train_scores.mean(1), train_scores.std(1)
    test_mean, test_std = test_scores.mean(1), test_scores.std(1)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.15, color=ACCENT)
    ax.fill_between(train_sizes, test_mean - test_std, test_mean + test_std, alpha=0.15, color=POS_COLOR)
    ax.plot(train_sizes, train_mean, "o-", color=ACCENT, label="Training score")
    ax.plot(train_sizes, test_mean, "o-", color=POS_COLOR, label="Cross-validation score")
    ax.set_title("Learning Curve")
    ax.set_xlabel("Training examples")
    ax.set_ylabel("Accuracy")
    ax.legend(loc="best")
    return _save(fig, name)


def plot_shap_summary(shap_values, X, name: str = "shap_summary_plot.png") -> str:
    import shap  # local import keeps the dependency optional

    fig, ax = plt.subplots(figsize=(11, 8))
    shap.summary_plot(shap_values, X, show=False, plot_size=(11, 8))
    ax.figure = plt.gcf()
    return _save(plt.gcf(), name)


def plot_shap_beeswarm(shap_values, X, name: str = "shap_beeswarm_plot.png") -> str:
    import shap  # local import keeps the dependency optional

    plt.figure(figsize=(11, 8))
    shap.plots.beeswarm(shap_values, show=False, plot_size=(11, 8))
    return _save(plt.gcf(), name)


def plot_outlier_analysis(df: pd.DataFrame, name: str = "outlier_analysis.png") -> str:
    cols = [c for c in NUMERIC_COLUMNS if c in df.columns]
    n = len(cols)
    fig, axes = plt.subplots(n, 1, figsize=(10, 3 * n))
    if n == 1:
        axes = [axes]
    for ax, col in zip(axes, cols):
        sns.boxplot(x=df[col].dropna(), ax=ax, color=ACCENT)
        ax.set_title(f"Outlier inspection - {col}")
    return _save(fig, name)


def generate_eda_visualizations(df: pd.DataFrame, corr: pd.DataFrame) -> dict:
    """Generate exploratory (model-independent) figures."""

    LOGGER.info("Generating EDA visualisations...")
    return {
        "missing_heatmap": plot_missing_heatmap(df),
        "distributions": plot_distributions(df),
        "boxplots": plot_boxplots(df),
        "violin": plot_violin(df),
        "scatter": plot_scatter(df),
        "pairplot": plot_pairplot(df),
        "correlation": plot_correlation_heatmap(corr),
        "disease_distribution": plot_disease_distribution(df),
        "demographics": plot_demographics(df),
        "outlier_analysis": plot_outlier_analysis(df),
    }


def generate_model_visualizations(
    df: pd.DataFrame,
    importances: pd.DataFrame,
    y_test,
    y_pred,
    y_proba,
    best_estimator,
    X_full,
    y_full,
    shap_values=None,
    X_shap=None,
) -> dict:
    """Generate model-dependent figures (importance, metrics, learning, SHAP)."""

    LOGGER.info("Generating model visualisations...")
    paths: dict[str, str] = {
        "feature_importance": plot_feature_importance(importances),
        "roc": plot_roc(y_test, y_proba),
        "confusion_matrix": plot_confusion_matrix(y_test, y_pred),
        "precision_recall": plot_precision_recall(y_test, y_proba),
        "learning_curve": plot_learning_curve(best_estimator, X_full, y_full),
    }
    if shap_values is not None and X_shap is not None:
        paths["shap_summary"] = plot_shap_summary(shap_values, X_shap)
        paths["shap_beeswarm"] = plot_shap_beeswarm(shap_values, X_shap)
    return paths
