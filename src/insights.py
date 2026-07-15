"""Business / clinical insights derived from the analysis artefacts."""

from __future__ import annotations

from config import COLUMN_DESCRIPTIONS, TARGET_COLUMN


def generate_insights(
    df,
    statistics: dict,
    model_comparison: "pd.DataFrame",  # noqa: F821
    feature_importance: "pd.DataFrame",  # noqa: F821
    eval_result: dict,
    cleaning_report: dict,
) -> dict:
    """Build a structured insights dictionary for reporting and dashboards."""

    prevalence = float(df[TARGET_COLUMN].mean())
    n_patients = len(df)

    target_corr = statistics["target_correlation"]
    top_risk = target_corr.head(3).to_dict("records")

    corr = statistics["correlation"]
    # Strongest pair-wise correlation (excluding self).
    strong_pairs = []
    seen = set()
    for i in corr.columns:
        for j in corr.columns:
            if i != j and (i, j) not in seen and (j, i) not in seen:
                seen.add((i, j))
                strong_pairs.append((i, j, corr.loc[i, j]))
    strong_pairs.sort(key=lambda x: abs(x[2]), reverse=True)
    strongest = strong_pairs[0] if strong_pairs else ("-", "-", 0.0)

    top_features = feature_importance.head(5).to_dict("records")

    insights = {
        "dataset_summary": {
            "n_patients": n_patients,
            "disease_prevalence": round(prevalence, 4),
            "n_features": df.shape[1] - 1,
        },
        "highest_risk_factors": [
            {
                "feature": r["feature"],
                "description": COLUMN_DESCRIPTIONS.get(r["feature"], r["feature"]),
                "correlation": r["correlation_with_target"],
            }
            for r in top_risk
        ],
        "strongest_correlation_pair": {
            "feature_a": strongest[0],
            "feature_b": strongest[1],
            "correlation": strongest[2],
        },
        "important_biomarkers": [
            {"feature": r["feature"], "importance": r["importance"]} for r in top_features
        ],
        "data_quality": {
            "duplicates_removed": cleaning_report.get("duplicates_removed", 0),
            "missing_after": cleaning_report.get("missing_after", 0),
            "outliers": cleaning_report.get("outliers", {}),
        },
        "key_findings": [
            f"The dataset contains {n_patients} patient records with a disease "
            f"prevalence of {prevalence:.1%}.",
            f"The single strongest predictor of disease is "
            f"'{top_risk[0]['feature']}' (correlation "
            f"{top_risk[0]['correlation_with_target']:.2f}).",
            f"The best model achieves a test ROC-AUC of "
            f"{eval_result['metrics']['roc_auc']:.3f} with "
            f"{eval_result['metrics']['accuracy']:.1%} accuracy.",
            f"Top model overall: {model_comparison.iloc[0]['model']}.",
        ],
        "clinical_recommendations": [
            "Prioritise monitoring of patients with reduced maximum heart rate "
            "and elevated ST-depression (oldpeak).",
            "Use the model as a triage aid rather than a replacement for "
            "clinical diagnosis.",
            "Collect complete BMI/angiographic data to reduce missingness and "
            "improve generalisation.",
            "Re-validate the model on a larger, demographically diverse cohort "
            "before any deployment.",
        ],
    }
    return insights
