# Corporate Bankruptcy Prediction: Classical Scoring vs. Machine Learning

This repository contains the code and summarized output tables for an empirical BDA Project comparing classical econometric bankruptcy prediction models (Altman Z-score, Ohlson O-score, and re-estimated logistic regressions) against non-linear tree-based machine learning models (Random Forest and XGBoost).

## Research Objective

To evaluate whether non-linear ensemble methods improve out-of-time bankruptcy risk ranking and minority-class detection under severe class imbalance compared to traditional linear scoring benchmarks, while preserving economic interpretability via SHAP analysis.

## Methodology & Validation Strategy

- **Chronological Out-of-Time Split** (to prevent temporal data leakage):
  - **Training set:** 1999–2011
  - **Validation set:** 2012–2014 (used for model selection and per-model threshold tuning)
  - **Test set:** 2015–2018 (final out-of-time evaluation)
- **Models Compared:**
  - **Classical specifications:** Original Altman Z-score (negated as `-Z` so higher values indicate higher distress risk) and original Ohlson O-score probability formula.
  - **Econometric benchmarks:** Re-estimated logistic regressions using Altman ratios and Ohlson variables.
  - **Machine Learning models:** Random Forest and XGBoost.
- **Evaluation Metrics:**
  - `PR-AUC` (primary ranking metric under class imbalance)
  - `F2-score` (with classification thresholds optimized per model on the validation set)
  - `top10%_capture` (share of bankruptcies captured in the highest-risk decile)
  - `ROC-AUC` (measures a model's ability to rank positive cases above negative cases)
  - **Statistical Significance:** 1,000-iteration stratified bootstrap test comparing the best ML model (selected on validation `PR-AUC`) against classical benchmarks on the test set (`PR-AUC` difference, 95% confidence interval, and two-sided p-value).
- **Interpretability:** SHAP values used to identify key financial ratios and risk triggers driving predictions.

## Repository Structure
```text
.
├── README.md                          # Project overview and instructions
├── notebooks                          # Full analysis notebook (EDA, modeling, bootstrap, SHAP)
    └── Bankruptcy_Prediction.ipynb
├── data                               # Original dataset from Kaggle
    └── american_bankruptcy.csv
└── outputs
    ├── test_results.csv               # Summary performance metrics across all models
    ├── bootstrap_significance.csv     # Bootstrap PR-AUC differences, 95% CIs, and p-values
    ├── risk_deciles.csv               # Bankruptcy distribution across predicted risk deciles
    └── risk_triggers.csv              # Case-level top risk features / triggers
