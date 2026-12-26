# Credit Default Risk

<img src="assets/banner.svg" alt="Credit Default Risk" width="100%">

[![checks](https://github.com/sulemanliaqat17-maker/credit-default-risk/actions/workflows/checks.yml/badge.svg)](https://github.com/sulemanliaqat17-maker/credit-default-risk/actions/workflows/checks.yml)

Predicting which loan applicants will struggle to repay, using 307,511 real applications from the Home Credit dataset.

Only 8.1% of applicants default. A model that approves everyone would be 92% accurate and completely useless, so we judged models on ROC-AUC and on how good their probabilities are.

## Results

Scores on 61,503 applications the models never saw:

| Model | ROC-AUC | Brier score |
|---|---|---|
| **Logistic regression** | **0.746** | **0.0685** |
| Random forest | 0.734 | 0.0702 |
| Decision tree | 0.709 | 0.0702 |

The simplest model won, and its cross-validation score (0.743) matches its test score.

<img src="reports/fig_roc_pr_curves.png" alt="ROC and precision-recall curves for each model" width="100%">

## What mattered

- **No leakage.** The data was split before any filling, scaling or encoding was fitted.
- **A hidden error in the data.** Some applicants appeared to have been employed for about 1,000 years. That was a placeholder value, so we marked it and removed it.
- **Useful ratios.** Loan to income, instalment to income and income per family member say more than the raw amounts.

## Run it

1. Download the [Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk) data and put the CSV files in `home-credit-default-risk/`.
2. Train the models, then start the demo:

```bash
pip install -r requirements.txt
python3 src/run_pipeline.py
streamlit run app.py
```

The full write-up is in [the project report](reports/DS_Project_Report.md).

## Team

| Name | Part |
|---|---|
| Muhammad Suleman | Data cleaning, feature engineering, pipeline and app |
| Usman Ashfaq | Data exploration, modelling and model comparison |

---

Built by [Muhammad Suleman](https://github.com/sulemanliaqat17-maker). [Read the case study](https://muhammad-suleman-ai.vercel.app/projects/credit-default-risk).
