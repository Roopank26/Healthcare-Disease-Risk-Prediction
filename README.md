# Real-World Healthcare Data Analysis & Disease Risk Prediction

> End-to-end Data Science portfolio project: **Data Collection → Cleaning → EDA →
> Statistical Analysis → Feature Engineering → Machine Learning → Evaluation →
> SHAP Explainability → Dashboard → Reporting**, built on a real public dataset.

[![Python](https://img.shields.io/badge/Python-3.13-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.x-orange.svg)](https://scikit-learn.org/)

---

## 1. Overview

This repository demonstrates the **complete data-science workflow** applied to the
**UCI Heart Disease** dataset (303 patient records, 13 clinical predictors). The
goal is to predict the presence of heart disease and to *explain* the model's
decisions in clinically meaningful terms using **SHAP**.

Everything is reproducible from a single command:

```bash
python src/pipeline.py
```

The pipeline loads the data, cleans it, engineers features, trains and tunes
**8 machine-learning models** with cross-validation and `GridSearchCV`, selects
the best model, evaluates it, generates SHAP explanations, builds an interactive
Plotly dashboard, and produces four PDF reports.

---

## 2. Dataset

| Attribute | Detail |
|-----------|--------|
| **Source** | [UCI Machine Learning Repository — Heart Disease](https://archive.ics.uci.edu/ml/datasets/Heart+Disease) (Cleveland subset) |
| **Records** | 303 patients |
| **Features** | 13 clinical predictors (age, sex, chest-pain type, resting BP, cholesterol, fasting blood sugar, resting ECG, max heart rate, exercise-induced angina, ST depression, slope, number of major vessels, thalassemia) |
| **Target** | `target` — binarised to **1 = heart disease present** (>50% diameter narrowing), **0 = absent** |
| **Real-world issues handled** | Missing values (`?` in `ca`/`thal`), duplicate rows, outliers, categorical encoding, feature scaling |

> No synthetic data is used. The raw CSV (`dataset/raw_dataset.csv`) is bundled so
> the project runs fully offline.

---

## 3. Project Structure

```
Healthcare-Disease-Risk-Prediction/
├── dataset/
│   ├── raw_dataset.csv          # bundled UCI Heart Disease data
│   └── cleaned_dataset.csv      # produced by the pipeline
├── models/
│   ├── trained_model.pkl        # best fitted pipeline (joblib)
│   ├── scaler.pkl               # fitted StandardScaler
│   ├── features.json            # feature & model metadata
│   └── model_comparison.csv     # cross-validated leaderboard
├── notebooks/
│   └── real_world_data_analysis.ipynb   # fully executed walkthrough
├── reports/
│   ├── Healthcare Analysis Report.pdf
│   ├── Model Evaluation Report.pdf
│   ├── Business Insights Report.pdf
│   ├── Prediction Summary.pdf
│   ├── summary_statistics.csv
│   └── figures/                 # all saved visualisations
├── dashboard/
│   ├── dashboard.html           # interactive Plotly dashboard
│   └── dashboard.png            # static preview
├── src/
│   ├── config.py                # paths, schema, logging
│   ├── load_data.py             # load + validation
│   ├── preprocessing.py         # clean, outliers, encode, scale
│   ├── feature_engineering.py   # derived features
│   ├── statistical_analysis.py  # descriptive & association stats
│   ├── visualization.py         # every plot
│   ├── model_training.py        # 8 models + GridSearchCV
│   ├── evaluation.py            # metrics & feature importance
│   ├── insights.py              # business / clinical insights
│   ├── dashboard.py             # Plotly dashboard
│   ├── reports.py               # PDF report generation
│   └── pipeline.py              # end-to-end orchestrator
├── README.md
├── requirements.txt
├── LICENSE
└── .gitignore
```

---

## 4. Installation

```bash
# Clone / download the repository, then:
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Tech stack:** Python 3.13 · Pandas · NumPy · Matplotlib · Seaborn · Plotly ·
Scikit-learn · SciPy · XGBoost · SHAP · Joblib · ReportLab · Jupyter.

---

## 5. Usage

Run the full automated pipeline:

```bash
python src/pipeline.py
```

Or explore interactively in the notebook:

```bash
jupyter notebook notebooks/real_world_data_analysis.ipynb
```

---

## 6. Methodology

1. **Data Loading & Validation** — schema enforced, `?` placeholders coerced to
   `NaN`, target binarised to a clinical diagnosis.
2. **Cleaning** — duplicates removed, numeric missing values imputed with the
   median, categorical missing values with the mode, numeric outliers treated
   with IQR winsorisation (leakage-safe via `ColumnTransformer`).
3. **Feature Engineering** — `age_group` banding plus physiological ratios
   (`hr_age_ratio`, `chol_hr_ratio`, `bp_chol_ratio`).
4. **Statistical Analysis** — descriptive stats, Pearson correlation & covariance
   matrices, point-biserial significance tests.
5. **EDA** — univariate, bivariate and multivariate visualisations (histograms,
   boxplots, violin plots, scatter, pair plots, heatmaps).
6. **Modelling** — 8 models (Logistic Regression, Decision Tree, Random Forest,
   Gradient Boosting, SVM, KNN, Naive Bayes, XGBoost) tuned with `GridSearchCV`
   and 5-fold stratified cross-validation.
7. **Evaluation** — accuracy, precision, recall, F1, ROC-AUC, confusion matrix,
   classification report.
8. **Explainability** — SHAP summary & beeswarm plots identify positive/negative
   contributors.
9. **Insights & Reporting** — business/clinical insights + interactive dashboard
   and four PDF reports.

---

## 7. Results

**Best model:** *Logistic Regression* (selected by cross-validated ROC-AUC).

**Held-out test performance:**

| Metric | Score |
|--------|-------|
| Accuracy | **0.9016** |
| Precision | **0.8667** |
| Recall | **0.9286** |
| F1-Score | **0.8966** |
| ROC-AUC | **0.9740** |

**Cross-validated model leaderboard (ROC-AUC):**

| Rank | Model | CV ROC-AUC |
|------|-------|-----------|
| 1 | Logistic Regression | 0.9178 |
| 2 | Random Forest | 0.9168 |
| 3 | SVM | 0.9125 |
| 4 | XGBoost | 0.9013 |
| 5 | Gradient Boosting | 0.8953 |
| 6 | KNN | 0.8922 |
| 7 | Naive Bayes | 0.8880 |
| 8 | Decision Tree | 0.7949 |

> Exact numbers are regenerated on every run and saved to
> `models/model_comparison.csv`.

**Key clinical finding (SHAP):** maximum heart rate (`thalach`) and ST-depression
(`oldpeak`) are the dominant predictors — consistent with established cardiology
knowledge — confirming the model learns clinically valid signal.

---

## 8. Visualisations (17+)

Histogram · Boxplot · Violin Plot · Scatter · Pair Plot · Correlation Heatmap ·
Missing-Values Heatmap · Disease Distribution · Demographics · Outlier Analysis ·
Feature Importance · ROC Curve · Confusion Matrix · Precision-Recall Curve ·
Learning Curve · SHAP Summary · SHAP Beeswarm — all saved under `reports/figures/`.

---

## 9. Dashboard & Reports

- **`dashboard/dashboard.html`** — interactive Plotly dashboard (KPIs, demographics,
  correlations, prediction results, feature importance, SHAP, model comparison,
  business insights).
- **`reports/*.pdf`** — Healthcare Analysis, Model Evaluation, Business Insights and
  Prediction Summary reports.

---

## 10. License

Released under the [MIT License](LICENSE). The UCI Heart Disease dataset is used
under its original distribution terms.

---

## 11. Suggested GitHub Topics

`healthcare-analytics` · `machine-learning` · `heart-disease` · `predictive-analytics`
· `shap` · `explainable-ai` · `scikit-learn` · `data-science` · `eda`
· `data-visualization` · `python` · `portfolio-project`
