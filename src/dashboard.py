"""Interactive Plotly dashboard assembled into a single self-contained HTML file."""

from __future__ import annotations

import matplotlib
from pathlib import Path

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
from plotly.io import to_html  # noqa: E402

from config import (  # noqa: E402
    COLUMN_DESCRIPTIONS,
    DASHBOARD_DIR,
    FIGURES_DIR,
    LOGGER,
    TARGET_COLUMN,
)


def _kpi_card(title: str, value: str, color: str) -> str:
    return (
        f'<div class="kpi" style="border-left:6px solid {color}">'
        f"<h3>{title}</h3><p>{value}</p></div>"
    )


def _section(title: str, body: str) -> str:
    return f'<div class="section"><h2>{title}</h2>{body}</div>'


def generate_dashboard(
    df: pd.DataFrame,
    statistics: dict,
    model_comparison: pd.DataFrame,
    eval_result: dict,
    feature_importance: pd.DataFrame,
    insights: dict,
    figure_paths: dict,
    best_model_name: str,
) -> str:
    """Render the interactive dashboard and persist it as ``dashboard.html``."""

    LOGGER.info("Building interactive Plotly dashboard...")
    parts: list[str] = []

    # --------------------------------------------------------------- header
    prevalence = insights["dataset_summary"]["disease_prevalence"]
    kpis = "".join(
        [
            _kpi_card("Patients", str(insights["dataset_summary"]["n_patients"]), "#2c7fb8"),
            _kpi_card("Disease Prevalence", f"{prevalence:.1%}", "#d95f02"),
            _kpi_card(
                "Best Model ROC-AUC",
                f"{eval_result['metrics']['roc_auc']:.3f}",
                "#1b9e77",
            ),
            _kpi_card("Test Accuracy", f"{eval_result['metrics']['accuracy']:.1%}", "#7570b3"),
        ]
    )
    header = (
        "<div class='header'><h1>Healthcare Analytics Dashboard</h1>"
        f"<p>UCI Heart Disease &middot; Best model: <b>{best_model_name}</b></p>"
        f"<div class='kpis'>{kpis}</div></div>"
    )
    parts.append(header)

    # --------------------------------------------------- dataset overview
    overview_html = df.describe().round(2).to_html(
        classes="table", border=0
    )
    parts.append(_section("Dataset Overview", overview_html))

    # ------------------------------------------------------ demographics
    demo_fig = px.histogram(
        df, x="age", color=TARGET_COLUMN, nbins=20,
        title="Age Distribution by Diagnosis", barmode="overlay",
    )
    sex_fig = px.histogram(
        df, x="sex", color=TARGET_COLUMN, title="Sex Distribution (1=male, 0=female)",
        barmode="group",
    )
    parts.append(
        _section(
            "Patient Demographics",
            to_html(demo_fig, include_plotlyjs=False, full_html=False)
            + to_html(sex_fig, include_plotlyjs=False, full_html=False),
        )
    )

    # --------------------------------------------------- disease distribution
    dist_fig = px.bar(
        df[TARGET_COLUMN].value_counts().sort_index().rename_axis("diagnosis").reset_index(name="count"),
        x="diagnosis", y="count", title="Heart Disease Distribution",
        color="diagnosis", text="count",
    )
    parts.append(_section("Disease Distribution", to_html(dist_fig, include_plotlyjs=False, full_html=False)))

    # ------------------------------------------------------- correlations
    corr = statistics["correlation"]
    corr_fig = go.Figure(
        data=go.Heatmap(
            z=corr.values,
            x=list(corr.columns),
            y=list(corr.index),
            colorscale="RdBu",
            zmid=0,
        )
    )
    corr_fig.update_layout(title="Feature Correlation Heatmap")
    parts.append(_section("Feature Correlations", to_html(corr_fig, include_plotlyjs=False, full_html=False)))

    # ------------------------------------------------- prediction results
    cm = eval_result["classification_report"]
    conf = pd.DataFrame(
        [[cm["0"]["precision"], cm["0"]["recall"]], [cm["1"]["precision"], cm["1"]["recall"]]]
    )
    roc_fig = px.line(title="ROC Curve (see figure set)")
    parts.append(
        _section(
            "Prediction Results",
            f"<p>Accuracy: <b>{eval_result['metrics']['accuracy']:.3f}</b> &middot; "
            f"Precision: <b>{eval_result['metrics']['precision']:.3f}</b> &middot; "
            f"Recall: <b>{eval_result['metrics']['recall']:.3f}</b> &middot; "
            f"F1: <b>{eval_result['metrics']['f1_score']:.3f}</b> &middot; "
            f"ROC-AUC: <b>{eval_result['metrics']['roc_auc']:.3f}</b></p>"
            + f"<img src='../reports/figures/confusion_matrix.png' width='420'/>"
            + f"<img src='../reports/figures/roc_curve.png' width='420'/>",
        )
    )

    # --------------------------------------------------- feature importance
    fi = feature_importance.head(12).copy()
    fi["label"] = fi["feature"].map(lambda f: COLUMN_DESCRIPTIONS.get(f, f))
    fi_fig = px.bar(
        fi.sort_values("importance"),
        x="importance", y="label", orientation="h",
        title="Top Feature Importance", color="importance",
    )
    parts.append(_section("Feature Importance", to_html(fi_fig, include_plotlyjs=False, full_html=False)))

    # -------------------------------------------------- SHAP explainability
    shap_html = (
        "<p>SHAP quantifies each feature's contribution to individual "
        "predictions. Positive values push toward a disease diagnosis, negative "
        "values push away from it.</p>"
    )
    if "shap_summary" in figure_paths:
        shap_html += f"<img src='../reports/figures/shap_summary_plot.png' width='700'/>"
    if "shap_beeswarm" in figure_paths:
        shap_html += f"<img src='../reports/figures/shap_beeswarm_plot.png' width='700'/>"
    parts.append(_section("SHAP Explainability", shap_html))

    # ------------------------------------------------------- model comparison
    cmp_html = model_comparison.to_html(classes="table", border=0)
    parts.append(_section("Model Comparison", cmp_html))

    # ------------------------------------------------------- business insights
    findings = "".join(f"<li>{f}</li>" for f in insights["key_findings"])
    recs = "".join(f"<li>{r}</li>" for r in insights["clinical_recommendations"])
    insights_html = (
        f"<h3>Key Findings</h3><ul>{findings}</ul>"
        f"<h3>Clinical Recommendations</h3><ul>{recs}</ul>"
    )
    parts.append(_section("Business Insights", insights_html))

    css = """
    <style>
      body { font-family: 'Segoe UI', Arial, sans-serif; margin: 0;
             background: #f4f6f8; color: #222; }
      .header { background: linear-gradient(90deg,#2c7fb8,#1b9e77); color:#fff;
                padding: 24px 32px; }
      .header h1 { margin: 0; }
      .kpis { display: flex; gap: 16px; margin-top: 16px; flex-wrap: wrap; }
      .kpi { background: rgba(255,255,255,.15); padding: 12px 18px; border-radius: 8px; min-width: 140px; }
      .kpi h3 { margin: 0; font-size: 13px; font-weight: 500; }
      .kpi p { margin: 4px 0 0; font-size: 22px; font-weight: 700; }
      .section { background:#fff; margin: 20px 32px; padding: 18px 22px; border-radius: 10px;
                 box-shadow: 0 1px 4px rgba(0,0,0,.08); }
      .section h2 { border-bottom: 2px solid #2c7fb8; padding-bottom: 6px; }
      table.table { border-collapse: collapse; width: 100%; }
      table.table th, table.table td { border: 1px solid #ddd; padding: 6px 10px; }
      table.table th { background:#eef3f6; }
    </style>
    """

    plotly_js = to_html(
        go.Figure(), include_plotlyjs=True, full_html=False
    )
    body = "".join(parts)
    html = f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>Healthcare Dashboard</title>{css}</head><body>{plotly_js}{body}</body></html>"

    out = DASHBOARD_DIR / "dashboard.html"
    out.write_text(html, encoding="utf-8")
    LOGGER.info("Dashboard saved: %s", out.name)

    preview_path = _save_dashboard_preview(df, insights, feature_importance, eval_result, best_model_name)
    LOGGER.info("Dashboard preview saved: %s", Path(preview_path).name)
    return str(out)


def _save_dashboard_preview(df, insights, feature_importance, eval_result, best_model_name) -> str:
    """Render a static PNG preview of the dashboard for quick sharing."""

    from pathlib import Path

    from config import DASHBOARD_DIR

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle(f"Healthcare Dashboard Preview  |  Best model: {best_model_name}", fontsize=16)

    axes[0, 0].bar(
        ["Prevalence", "Accuracy", "ROC-AUC"],
        [
            insights["dataset_summary"]["disease_prevalence"],
            eval_result["metrics"]["accuracy"],
            eval_result["metrics"]["roc_auc"],
        ],
        color=["#d95f02", "#2c7fb8", "#1b9e77"],
    )
    axes[0, 0].set_title("Key KPIs")
    axes[0, 0].set_ylim(0, 1)

    top = feature_importance.head(8).iloc[::-1]
    labels = [COLUMN_DESCRIPTIONS.get(f, f) for f in top["feature"]]
    axes[0, 1].barh(labels, top["importance"])
    axes[0, 1].set_title("Top Feature Importance")

    counts = df[TARGET_COLUMN].value_counts().sort_index()
    axes[1, 0].bar(counts.index.astype(str), counts.values, color=["#1b9e77", "#d95f02"])
    axes[1, 0].set_title("Disease Distribution")

    axes[1, 1].axis("off")
    axes[1, 1].text(0.05, 0.9, "Clinical Recommendations", fontsize=12, weight="bold")
    recs = "\n".join(f"- {r}" for r in insights["clinical_recommendations"][:4])
    axes[1, 1].text(0.05, 0.6, recs, fontsize=9, va="top", wrap=True)

    path = DASHBOARD_DIR / "dashboard.png"
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return str(path)
