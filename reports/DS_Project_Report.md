# Home Credit Default Risk — Final Project Report

**Course:** Data Science (Fall 2026)  
**Department:** Software Engineering, FAST-NUCES  

---

## Work Distribution

| Team member | Assigned Responsibilities |
| :--- | :--- |
| **Suleman** | Phase 1 (Data Cleaning & Anti-Leakage Split), Phase 3 (Domain Feature Engineering & Preprocessing Pipeline), Phase 6 (GitHub Setup & Streamlit Frontend) |
| **Usman Ashfaq** | Phase 2 (EDA & Correlation Analysis), Phase 4 (OLS Diagnostic, Logistic Regression Suite, Decision Tree & Random Forest), Phase 5 (Model Comparison, ROC/PR Curves & Report) |

---

## Phase 1: Data Cleaning
- **Dataset Shapes:** `application_train.csv` has **307,511 rows and 122 columns**; `application_test.csv` has **48,744 rows and 121 columns**.
- **Missing Values:** Dropped **41 columns** that had more than 50% missing values. Remaining numeric missing values were imputed with the **median**, and categorical missing values with the **most frequent** category (inside the training pipeline to prevent data leakage).
- **Anomaly & Outlier Fixes:**
  - Flagged `DAYS_EMPLOYED == 365243` in `DAYS_EMPLOYED_ANOM` and replaced the sentinel with `NaN`.
  - Converted negative day counts (`DAYS_BIRTH`, `DAYS_EMPLOYED`, `DAYS_ID_PUBLISH`) into positive year scales.
  - Replaced rare `XNA` entries in `CODE_GENDER` with `NaN`.
  - Clipped extreme outliers in `AMT_INCOME_TOTAL` and `AMT_CREDIT` at the 99th percentile (computed on the training set only).
- **Anti-Leakage Split:** Performed an 80/20 stratified split (`246,008` train / `61,503` test) before fitting any imputer, scaler, or encoder.

---

## Phase 2: Exploratory Data Analysis (EDA)
- **Target Imbalance:** `TARGET = 0` (Repaid) is **91.9%**, while `TARGET = 1` (Default) is **8.1%**. Because of this imbalance, a dummy model predicting all `0`s would achieve 91.9% accuracy, making **Accuracy** invalid as a primary metric. We use **ROC-AUC** instead.
- **Visualizations:** Generated `fig_target_imbalance.png`, `fig_distributions.png`, `fig_default_rates.png`, and `fig_correlations.png` in `reports/`.

---

## Phase 3: Feature Engineering & Pipeline
Engineered 5 simple domain features:
1. `CREDIT_INCOME_RATIO = AMT_CREDIT / AMT_INCOME_TOTAL`
2. `ANNUITY_INCOME_RATIO = AMT_ANNUITY / AMT_INCOME_TOTAL`
3. `CREDIT_TERM = AMT_ANNUITY / AMT_CREDIT`
4. `DAYS_EMPLOYED_PERCENT = DAYS_EMPLOYED_YEARS / AGE_YEARS`
5. `INCOME_PER_PERSON = AMT_INCOME_TOTAL / CNT_FAM_MEMBERS`

Used a `ColumnTransformer` with `StandardScaler` for numeric features, `OneHotEncoder` for low-cardinality categoricals, and `OrdinalEncoder` for high-cardinality categoricals.

---

## Phase 4: Modeling
- **Diagnostic OLS Linear Regression:** Produced **10.88%** out-of-range predictions (`Min: -1.197`, `Max: 0.394`), confirming that OLS is unsuitable for binary classification.
- **Classification Models:** Trained Vanilla Logistic Regression, Ridge (L2) Logistic Regression, Lasso (L1) Logistic Regression (which zeroed out **31 / 126** features), Decision Tree (`max_depth=5`), and Random Forest (`100` trees, `max_depth=8`).

---

## Phase 5: Model Evaluation & Comparison

| Model | 5-Fold CV ROC-AUC | Test ROC-AUC | P/R/F1 (@0.50) | P/R/F1 (@0.15) | Log-Loss | Brier Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (Vanilla) | 0.7425 ± 0.0027 | 0.7461 | 0.52 / 0.01 / 0.02 | 0.24 / 0.38 / 0.29 | 0.2496 | 0.0685 |
| **Logistic Regression (Ridge L2, C=0.1)** | **0.7425 ± 0.0027** | **0.7462** | 0.52 / 0.01 / 0.02 | 0.24 / 0.39 / 0.29 | **0.2496** | **0.0685** |
| Logistic Regression (Lasso L1, C=0.1) | 0.7426 ± 0.0026 | 0.7461 | 0.52 / 0.01 / 0.02 | 0.24 / 0.38 / 0.29 | 0.2496 | 0.0685 |
| Decision Tree (max_depth=5) | 0.7045 ± 0.0033 | 0.7087 | 0.00 / 0.00 / 0.00 | 0.20 / 0.39 / 0.27 | 0.2581 | 0.0702 |
| Random Forest (100 trees, depth=8) | 0.7292 ± 0.0012 | 0.7341 | 0.00 / 0.00 / 0.00 | 0.30 / 0.23 / 0.26 | 0.2577 | 0.0702 |

**Conclusion:** **Logistic Regression (Ridge L2, C=0.1)** achieved the highest Test ROC-AUC (**0.7462**) and lowest Log-Loss (**0.2496**), and was saved to `models/best_model.joblib` for the Streamlit demo app.
