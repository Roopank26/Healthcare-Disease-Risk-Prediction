"""PDF report generation with ReportLab (analysis, evaluation, insights, summary)."""

from __future__ import annotations

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from config import LOGGER, REPORTS_DIR

_STYLES = getSampleStyleSheet()
_H1 = ParagraphStyle("H1", parent=_STYLES["Title"], fontSize=20, spaceAfter=12)
_H2 = ParagraphStyle("H2", parent=_STYLES["Heading2"], textColor=colors.HexColor("#2c7fb8"))
_BODY = ParagraphStyle("Body", parent=_STYLES["BodyText"], fontSize=10, leading=14)


def _df_table(df: pd.DataFrame, max_rows: int = 30) -> Table:
    data = [list(df.columns)] + df.head(max_rows).astype(str).values.tolist()
    table = Table(data, repeatRows=1, hAlign="LEFT")
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2c7fb8")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eef3f6")]),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ]
        )
    )
    return table


def _save(doc: SimpleDocTemplate, story: list, name: str) -> str:
    path = REPORTS_DIR / name
    doc.filename = str(path)
    doc.build(story)
    LOGGER.info("Report saved: %s", path.name)
    return str(path)


def _img(path: str | None, width: float = 15 * cm) -> Image | Spacer:
    if not path:
        return Spacer(1, 0.2 * cm)
    from PIL import Image as PILImage  # local import keeps pillow optional

    try:
        with PILImage.open(path) as im:
            w, h = im.size
        ratio = h / w
        return Image(path, width=width, height=width * ratio)
    except Exception:
        return Spacer(1, 0.2 * cm)


def generate_analysis_report(df: pd.DataFrame, statistics: dict, cleaning_report: dict, quality: dict) -> str:
    doc = SimpleDocTemplate(str(REPORTS_DIR / "tmp.pdf"), pagesize=A4)
    story = [
        Paragraph("Healthcare Data Analysis Report", _H1),
        Paragraph("Dataset: UCI Heart Disease", _H2),
        Spacer(1, 0.3 * cm),
        Paragraph(
            f"Records: {quality['shape'][0]} &middot; Features: {quality['shape'][1]} &middot; "
            f"Duplicates removed: {cleaning_report.get('duplicates_removed', 0)} &middot; "
            f"Residual missing values: {cleaning_report.get('missing_after', 0)}",
            _BODY,
        ),
        Spacer(1, 0.3 * cm),
        Paragraph("Descriptive Statistics", _H2),
        _df_table(statistics["descriptive"].reset_index().rename(columns={"index": "feature"})),
        PageBreak(),
        Paragraph("Correlation Matrix", _H2),
        _df_table(statistics["correlation"].reset_index().rename(columns={"index": "feature"})),
        PageBreak(),
        Paragraph("Correlation with Target", _H2),
        _df_table(statistics["target_correlation"]),
        Spacer(1, 0.3 * cm),
        Paragraph("Point-Biserial Significance Tests", _H2),
        _df_table(statistics["point_biserial"]),
    ]
    return _save(doc, story, "Healthcare Analysis Report.pdf")


def generate_model_evaluation_report(
    model_comparison: pd.DataFrame, eval_result: dict, figure_paths: dict, best_model_name: str
) -> str:
    doc = SimpleDocTemplate(str(REPORTS_DIR / "tmp.pdf"), pagesize=A4)
    m = eval_result["metrics"]
    story = [
        Paragraph("Model Evaluation Report", _H1),
        Paragraph(f"Best model: {best_model_name}", _H2),
        Spacer(1, 0.3 * cm),
        Paragraph(
            f"Accuracy: {m['accuracy']:.3f} &middot; Precision: {m['precision']:.3f} &middot; "
            f"Recall: {m['recall']:.3f} &middot; F1: {m['f1_score']:.3f} &middot; "
            f"ROC-AUC: {m['roc_auc']:.3f}",
            _BODY,
        ),
        Spacer(1, 0.3 * cm),
        Paragraph("Model Comparison (Cross-Validated ROC-AUC)", _H2),
        _df_table(model_comparison[["model", "best_cv_roc_auc"]]),
        PageBreak(),
        Paragraph("Confusion Matrix", _H2),
        _img(figure_paths.get("confusion_matrix")),
        Paragraph("ROC Curve", _H2),
        _img(figure_paths.get("roc")),
        Paragraph("Precision-Recall Curve", _H2),
        _img(figure_paths.get("precision_recall")),
        Paragraph("Learning Curve", _H2),
        _img(figure_paths.get("learning_curve")),
    ]
    return _save(doc, story, "Model Evaluation Report.pdf")


def generate_business_insights_report(insights: dict) -> str:
    doc = SimpleDocTemplate(str(REPORTS_DIR / "tmp.pdf"), pagesize=A4)
    findings = "".join(f"<li>{f}</li>" for f in insights["key_findings"])
    recs = "".join(f"<li>{r}</li>" for r in insights["clinical_recommendations"])
    risk = "".join(
        f"<li>{r['description']} (corr={r['correlation']:.2f})</li>"
        for r in insights["highest_risk_factors"]
    )
    story = [
        Paragraph("Business & Clinical Insights Report", _H1),
        Paragraph("Highest Risk Factors", _H2),
        Paragraph(f"<ul>{risk}</ul>", _BODY),
        Paragraph("Key Findings", _H2),
        Paragraph(f"<ul>{findings}</ul>", _BODY),
        Paragraph("Clinical Recommendations", _H2),
        Paragraph(f"<ul>{recs}</ul>", _BODY),
        Paragraph("Important Biomarkers (modelling)", _H2),
        _df_table(pd.DataFrame(insights["important_biomarkers"])),
    ]
    return _save(doc, story, "Business Insights Report.pdf")


def generate_prediction_summary(
    eval_result: dict, feature_importance: pd.DataFrame, figure_paths: dict, best_model_name: str
) -> str:
    doc = SimpleDocTemplate(str(REPORTS_DIR / "tmp.pdf"), pagesize=A4)
    story = [
        Paragraph("Prediction Summary", _H1),
        Paragraph(f"Model: {best_model_name}", _H2),
        Spacer(1, 0.3 * cm),
        _df_table(
            pd.DataFrame(
                [
                    {"metric": k, "value": v}
                    for k, v in eval_result["metrics"].items()
                ]
            )
        ),
        Spacer(1, 0.3 * cm),
        Paragraph("Feature Importance", _H2),
        _df_table(feature_importance.head(12)),
        PageBreak(),
        Paragraph("SHAP Summary", _H2),
        _img(figure_paths.get("shap_summary")),
        Paragraph("SHAP Beeswarm", _H2),
        _img(figure_paths.get("shap_beeswarm")),
    ]
    return _save(doc, story, "Prediction Summary.pdf")
