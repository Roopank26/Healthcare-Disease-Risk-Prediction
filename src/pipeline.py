"""End-to-end pipeline orchestrator.

Running ``python src/pipeline.py`` executes the complete workflow:

    load -> inspect -> clean -> feature engineering -> statistics -> EDA
    -> train -> evaluate -> SHAP -> insights -> dashboard -> reports -> save

The process exits with code 0 on success and a non-zero code on any failure.
"""

from __future__ import annotations

import json
import sys
import warnings

import joblib
import pandas as pd

import matplotlib

matplotlib.use("Agg")
warnings.filterwarnings("ignore")

from config import (  # noqa: E402
    CLEANED_DATA_PATH,
    COLUMN_DESCRIPTIONS,
    FEATURES_PATH,
    FIGURES_DIR,
    LOGGER,
    METRICS_PATH,
    MODEL_PATH,
    RANDOM_STATE,
    REPORTS_DIR,
    SCALER_PATH,
    TARGET_COLUMN,
    TEST_SIZE,
    ensure_directories,
)
from load_data import assess_data_quality, load_raw_data, print_data_overview  # noqa: E402
from preprocessing import clean_data, get_feature_names  # noqa: E402
from feature_engineering import engineer_features  # noqa: E402
from statistical_analysis import run_statistical_analysis  # noqa: E402
from visualization import (  # noqa: E402
    generate_eda_visualizations,
    generate_model_visualizations,
    plot_shap_beeswarm,
    plot_shap_summary,
)
from model_training import train_and_compare  # noqa: E402
from evaluation import (  # noqa: E402
    cross_validate,
    evaluate_model,
    extract_feature_importance,
)
from insights import generate_insights  # noqa: E402
from dashboard import generate_dashboard  # noqa: E402
from reports import (  # noqa: E402
    generate_analysis_report,
    generate_business_insights_report,
    generate_model_evaluation_report,
    generate_prediction_summary,
)


def _compute_shap(best_pipeline, X_train, X_test):
    """Compute SHAP values for the best pipeline (tree-optimised, kernel fallback)."""

    import shap

    pre = best_pipeline.named_steps["pre"]
    clf = best_pipeline.named_steps["clf"]
    feat_names = get_feature_names(pre)

    X_eval = pre.transform(X_test.iloc[:80])
    if hasattr(clf, "feature_importances_"):
        explainer = shap.TreeExplainer(clf)
    else:
        try:
            explainer = shap.LinearExplainer(clf, X_eval)
        except Exception:
            explainer = shap.KernelExplainer(clf.predict_proba, X_eval[:30])
            X_eval = X_eval[:30]
    ev = explainer(X_eval)
    X_shap = pd.DataFrame(X_eval, columns=feat_names)
    return ev, X_shap


def main() -> int:
    ensure_directories()
    LOGGER.info("=" * 70)
    LOGGER.info("HEALTHCARE ANALYTICS PIPELINE STARTED")
    LOGGER.info("=" * 70)

    # 1. Load & inspect -------------------------------------------------------
    raw = load_raw_data()
    quality = assess_data_quality(raw)
    print_data_overview(raw)

    # 2. Clean ----------------------------------------------------------------
    cleaned, cleaning_report = clean_data(raw)
    cleaned.to_csv(CLEANED_DATA_PATH, index=False)
    LOGGER.info("Cleaned dataset saved: %s", CLEANED_DATA_PATH.name)

    # 3. Feature engineering --------------------------------------------------
    engineered, numeric_cols, categorical_cols = engineer_features(cleaned)

    # 4. Statistics -----------------------------------------------------------
    statistics = run_statistical_analysis(engineered)
    statistics["descriptive"].round(3).to_csv(REPORTS_DIR / "summary_statistics.csv")

    # 5. EDA visualisations ---------------------------------------------------
    eda_paths = generate_eda_visualizations(
        df=engineered, corr=statistics["correlation"]
    )

    # 6. Train / test split ---------------------------------------------------
    from sklearn.model_selection import train_test_split

    X = engineered.drop(columns=[TARGET_COLUMN])
    y = engineered[TARGET_COLUMN]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    # 7. Train & compare ------------------------------------------------------
    model_comparison, best_pipeline, best_name = train_and_compare(
        X, y, numeric_cols, categorical_cols
    )
    LOGGER.info("\n%s", model_comparison.to_string(index=False))

    # 8. Evaluate best model --------------------------------------------------
    eval_result = evaluate_model(best_pipeline, X_test, y_test)
    cv_result = cross_validate(best_pipeline, X, y)
    LOGGER.info("Cross-validation: %s", cv_result)

    # 9. Feature importance ---------------------------------------------------
    importances = extract_feature_importance(best_pipeline, X_train)

    # 10. Model-dependent visualisations --------------------------------------
    model_paths = generate_model_visualizations(
        df=engineered,
        importances=importances,
        y_test=y_test,
        y_pred=eval_result["y_pred"],
        y_proba=eval_result["y_proba"],
        best_estimator=best_pipeline,
        X_full=X,
        y_full=y,
    )
    figure_paths = {**eda_paths, **model_paths}

    # 11. SHAP ----------------------------------------------------------------
    try:
        ev, X_shap = _compute_shap(best_pipeline, X_train, X_test)
        figure_paths["shap_summary"] = plot_shap_summary(ev, X_shap)
        figure_paths["shap_beeswarm"] = plot_shap_beeswarm(ev, X_shap)
        LOGGER.info("SHAP explainability generated.")
    except Exception as exc:  # pragma: no cover - defensive
        LOGGER.warning("SHAP generation skipped: %s", exc)

    # 12. Insights ------------------------------------------------------------
    insights = generate_insights(
        engineered, statistics, model_comparison, importances, eval_result, cleaning_report
    )

    # 13. Dashboard -----------------------------------------------------------
    dashboard_path = generate_dashboard(
        df=engineered,
        statistics=statistics,
        model_comparison=model_comparison,
        eval_result=eval_result,
        feature_importance=importances,
        insights=insights,
        figure_paths=figure_paths,
        best_model_name=best_name,
    )

    # 14. Reports -------------------------------------------------------------
    generate_analysis_report(engineered, statistics, cleaning_report, quality)
    generate_model_evaluation_report(model_comparison, eval_result, figure_paths, best_name)
    generate_business_insights_report(insights)
    generate_prediction_summary(eval_result, importances, figure_paths, best_name)

    # 15. Persist artefacts ---------------------------------------------------
    joblib.dump(best_pipeline, MODEL_PATH)
    scaler = best_pipeline.named_steps["pre"].named_transformers_["num"].named_steps["scaler"]
    joblib.dump(scaler, SCALER_PATH)
    model_comparison.to_csv(METRICS_PATH, index=False)
    with FEATURES_PATH.open("w", encoding="utf-8") as fh:
        json.dump(
            {
                "target": TARGET_COLUMN,
                "numeric_features": numeric_cols,
                "categorical_features": categorical_cols,
                "model_features": get_feature_names(best_pipeline.named_steps["pre"]),
                "best_model": best_name,
            },
            fh,
            indent=2,
        )
    LOGGER.info("Model artefacts saved to %s", MODEL_PATH.parent)

    # 16. Summary -------------------------------------------------------------
    LOGGER.info("=" * 70)
    LOGGER.info("PIPELINE COMPLETED SUCCESSFULLY")
    LOGGER.info("Best model: %s", best_name)
    LOGGER.info("Metrics: %s", eval_result["metrics"])
    LOGGER.info("Reports: Healthcare/Model/Business/Prediction PDFs")
    LOGGER.info("Dashboard: %s", dashboard_path)
    LOGGER.info("Figures: %d saved", len(figure_paths))
    LOGGER.info("=" * 70)
    return 0


if __name__ == "__main__":
    sys.exit(main())
