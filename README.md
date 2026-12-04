# Job Salary Prediction — Classification & Regression

An end-to-end classical-ML pipeline on a 64k-row tabular dataset: a multiclass
classifier for vacation tier and a salary regressor, built from EDA through
preprocessing, model comparison, hyperparameter ablations, and honest evaluation.

## Problem

14 features (6 numeric, 8 categorical) describing employees. Two targets:
- **Classification** — `vacation` ∈ {No Vacation, Small, Medium, Large} (imbalanced:
  No Vacation ≈ 54%, Large ≈ 12%)
- **Regression** — `salary`

Train: 64,000 rows · Test: 16,000 (labels hidden).

## Approach

**EDA** — numeric stats + boxplots, categorical cardinality, class-balance analysis,
Pearson correlation (found a perfect 1.0 correlation between `experience_years` and
`total_days_worked`), and chi-square tests for categorical–target dependence.

**Preprocessing** — mode imputation for `remote_work` (~30% missing), IQR-based outlier
clipping (incl. the `salary` target for regression), **ordinal encoding** for naturally
ordered features (education, company size, skill bracket) + **one-hot** for the rest,
and `StandardScaler` fit on train only (no leakage). 13 → 41 feature columns.

**Modeling** — each task compares three model families with hyperparameter sweeps:
- Classification: Decision Tree (`max_depth`, `min_samples_leaf`), Random Forest
  (`n_estimators`), Logistic Regression (`C`). Primary metric: **macro-F1** (imbalance).
- Regression: Linear Regression, Ridge & Lasso (`alpha` sweep), Random Forest Regressor.

Plus per-class metrics, confusion matrix, and feature-importance analysis.

## Results

| Task | Best model | Metric | Score |
|------|-----------|--------|-------|
| Classification | Decision Tree (depth 10, min_leaf 20) | macro-F1 | 0.528 (acc 0.672) |
| Regression | Linear Regression | **R² 0.80** | MAE 13.2k · RMSE 16.6k |

**Findings:** deeper trees overfit hard (depth=None → 100% train / 58% val); the salary
relationship is essentially linear — regularization (Ridge/Lasso) and Random Forest gave
no gain over plain Linear Regression. The classifier's errors concentrate in the minority
`Medium` class (recall 21%), a direct effect of class imbalance; `education_level`,
`total_days_worked` and `company_size` drive ~83% of the tree's decisions.

## Tech stack
Python · scikit-learn · pandas · NumPy · SciPy · Matplotlib · seaborn

## Project structure

tema1_ml_CC.ipynb # notebook: EDA, preprocessing, models, ablations
tema1_ml_CC.py # script version (saves figures + Kaggle predictions)
raport_tema1_CC_1_Vlad2.pdf # report: analysis, tables, plots, interpretation


## Run
```bash
pip install scikit-learn pandas numpy scipy matplotlib seaborn
python tema1_ml_CC.py        # or open tema1_ml_CC.ipynb
```
