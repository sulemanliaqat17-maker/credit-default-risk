"""
Home Credit Default Risk - Simple & Leak-Free Data Science Pipeline
Team: Muhammad Suleman and Usman Ashfaq
"""

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score, roc_curve, precision_recall_curve,
    precision_score, recall_score, f1_score, log_loss, brier_score_loss
)

os.makedirs("reports", exist_ok=True)
os.makedirs("models", exist_ok=True)

# ==========================================
# PHASE 1: DATA ACQUISITION & CLEANING
# ==========================================
print("--- Phase 1: Loading & Cleaning Data ---")
train_df = pd.read_csv("home-credit-default-risk/application_train.csv")
test_df = pd.read_csv("home-credit-default-risk/application_test.csv")
print(f"Train shape: {train_df.shape}, Test shape: {test_df.shape}")

# Drop columns with > 50% missing values
missing_pct = train_df.isnull().mean()
cols_to_drop = missing_pct[missing_pct > 0.50].index.tolist()
print(f"Dropping {len(cols_to_drop)} columns with >50% missing values.")
train_df = train_df.drop(columns=cols_to_drop)

# Fix DAYS_EMPLOYED == 365243 anomaly
train_df["DAYS_EMPLOYED_ANOM"] = (train_df["DAYS_EMPLOYED"] == 365243).astype(int)
train_df["DAYS_EMPLOYED"] = train_df["DAYS_EMPLOYED"].replace(365243, np.nan)

# Convert negative days to positive years
train_df["AGE_YEARS"] = -train_df["DAYS_BIRTH"] / 365.25
train_df["DAYS_EMPLOYED_YEARS"] = -train_df["DAYS_EMPLOYED"] / 365.25
train_df["DAYS_ID_PUBLISH_YEARS"] = -train_df["DAYS_ID_PUBLISH"] / 365.25

# Replace rare 'XNA' in CODE_GENDER with NaN
if "CODE_GENDER" in train_df.columns:
    train_df["CODE_GENDER"] = train_df["CODE_GENDER"].replace("XNA", np.nan)

# ==========================================
# PHASE 3 (Part 1): SIMPLE DOMAIN FEATURES
# ==========================================
train_df["CREDIT_INCOME_RATIO"] = train_df["AMT_CREDIT"] / (train_df["AMT_INCOME_TOTAL"] + 1)
train_df["ANNUITY_INCOME_RATIO"] = train_df["AMT_ANNUITY"] / (train_df["AMT_INCOME_TOTAL"] + 1)
train_df["CREDIT_TERM"] = train_df["AMT_ANNUITY"] / (train_df["AMT_CREDIT"] + 1)
train_df["DAYS_EMPLOYED_PERCENT"] = train_df["DAYS_EMPLOYED_YEARS"] / (train_df["AGE_YEARS"] + 1)
train_df["INCOME_PER_PERSON"] = train_df["AMT_INCOME_TOTAL"] / (train_df["CNT_FAM_MEMBERS"] + 1)

# ==========================================
# PHASE 2: EXPLORATORY DATA ANALYSIS (EDA)
# ==========================================
print("--- Phase 2: Generating EDA Plots ---")
target_counts = train_df["TARGET"].value_counts()
plt.figure(figsize=(6, 4))
plt.bar(["Repaid (0)", "Default (1)"], target_counts.values, color=["steelblue", "salmon"])
plt.title("TARGET Class Distribution (Imbalanced)")
plt.ylabel("Number of Applicants")
for i, v in enumerate(target_counts.values):
    plt.text(i, v + 3000, f"{v:,} ({v/len(train_df)*100:.1f}%)", ha="center")
plt.tight_layout()
plt.savefig("reports/fig_target_imbalance.png", dpi=150)
plt.close()

# Continuous distributions
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].hist(train_df["AGE_YEARS"].dropna(), bins=30, color="steelblue", edgecolor="black")
axes[0].set_title("Applicant Age Distribution (Years)")
axes[0].set_xlabel("Age (Years)")
axes[1].hist(np.log1p(train_df["AMT_INCOME_TOTAL"].dropna()), bins=30, color="teal", edgecolor="black")
axes[1].set_title("Log(1 + Income) Distribution")
axes[1].set_xlabel("log1p(AMT_INCOME_TOTAL)")
plt.tight_layout()
plt.savefig("reports/fig_distributions.png", dpi=150)
plt.close()

# Default rate by Education Type
edu_default = train_df.groupby("NAME_EDUCATION_TYPE")["TARGET"].mean().sort_values()
plt.figure(figsize=(8, 4))
edu_default.plot(kind="barh", color="coral")
plt.title("Default Rate by Education Type")
plt.xlabel("Default Rate (Mean TARGET)")
plt.tight_layout()
plt.savefig("reports/fig_default_rates.png", dpi=150)
plt.close()

# Top correlations with TARGET
num_cols_all = train_df.select_dtypes(include=[np.number]).columns.tolist()
corrs = train_df[num_cols_all].corr()["TARGET"].drop("TARGET").dropna().sort_values()
top_corrs = pd.concat([corrs.head(5), corrs.tail(5)])
plt.figure(figsize=(8, 5))
top_corrs.plot(kind="barh", color=["steelblue" if x < 0 else "salmon" for x in top_corrs])
plt.title("Top Positive & Negative Correlations with TARGET")
plt.xlabel("Pearson Correlation")
plt.tight_layout()
plt.savefig("reports/fig_correlations.png", dpi=150)
plt.close()

# ==========================================
# STRICT ANTI-LEAKAGE TRAIN / TEST SPLIT
# ==========================================
X = train_df.drop(columns=["TARGET", "SK_ID_CURR"])
y = train_df["TARGET"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)

# Winsorize extreme outliers in AMT_INCOME_TOTAL & AMT_CREDIT using train quantiles only
for col in ["AMT_INCOME_TOTAL", "AMT_CREDIT"]:
    upper = X_train[col].quantile(0.99)
    X_train[col] = X_train[col].clip(upper=upper)
    X_test[col] = X_test[col].clip(upper=upper)

print(f"Train split: {X_train.shape}, Test split: {X_test.shape}")

# ==========================================
# PHASE 3 (Part 2): PREPROCESSING PIPELINE
# ==========================================
num_features = X_train.select_dtypes(include=[np.number]).columns.tolist()
cat_features = X_train.select_dtypes(include=["object", "string"]).columns.tolist()

low_card_cats = [c for c in cat_features if X_train[c].nunique() <= 10]
high_card_cats = [c for c in cat_features if X_train[c].nunique() > 10]

preprocessor = ColumnTransformer(
    transformers=[
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), num_features),
        ("low_cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore"))
        ]), low_card_cats),
        ("high_cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ord", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))
        ]), high_card_cats),
    ]
)

# ==========================================
# PHASE 4: MODELING (COURSE ALGORITHMS ONLY)
# ==========================================
print("--- Phase 4: Diagnostic OLS Linear Regression ---")
ols_pipe = Pipeline([("prep", preprocessor), ("model", LinearRegression())])
ols_pipe.fit(X_train, y_train)
ols_preds = ols_pipe.predict(X_test)
out_of_range = np.mean((ols_preds < 0) | (ols_preds > 1)) * 100
print(f"OLS out-of-range predictions (<0 or >1): {out_of_range:.2f}% | Min: {ols_preds.min():.3f}, Max: {ols_preds.max():.3f}")

models = {
    "Logistic Regression (Vanilla)": LogisticRegression(C=1e6, max_iter=500, random_state=42),
    "Logistic Regression (Ridge L2, C=0.1)": LogisticRegression(penalty="l2", C=0.1, max_iter=500, random_state=42),
    "Logistic Regression (Lasso L1, C=0.1)": LogisticRegression(penalty="l1", solver="liblinear", C=0.1, max_iter=500, random_state=42),
    "Decision Tree (max_depth=5)": DecisionTreeClassifier(max_depth=5, random_state=42),
    "Random Forest (100 trees, depth=8)": RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42, n_jobs=-1),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results = []

plt.figure(figsize=(12, 5))
ax1 = plt.subplot(1, 2, 1)
ax2 = plt.subplot(1, 2, 2)

best_auc = -1
best_model_name = None
best_pipe = None

for name, clf in models.items():
    print(f"Training {name}...")
    pipe = Pipeline([("prep", preprocessor), ("model", clf)])
    
    # 5-fold CV ROC-AUC
    cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
    
    # Fit on full training set and evaluate on held-out test set
    pipe.fit(X_train, y_train)
    y_prob = pipe.predict_proba(X_test)[:, 1]
    test_auc = roc_auc_score(y_test, y_prob)
    
    # Default threshold 0.50
    y_pred_05 = (y_prob >= 0.50).astype(int)
    p_05 = precision_score(y_test, y_pred_05, zero_division=0)
    r_05 = recall_score(y_test, y_pred_05, zero_division=0)
    f1_05 = f1_score(y_test, y_pred_05, zero_division=0)
    
    # Tuned threshold (e.g. 0.15 for imbalanced data)
    y_pred_tuned = (y_prob >= 0.15).astype(int)
    p_t = precision_score(y_test, y_pred_tuned, zero_division=0)
    r_t = recall_score(y_test, y_pred_tuned, zero_division=0)
    f1_t = f1_score(y_test, y_pred_tuned, zero_division=0)
    
    ll = log_loss(y_test, y_prob)
    bs = brier_score_loss(y_test, y_prob)
    
    results.append({
        "Model": name,
        "CV ROC-AUC": f"{cv_scores.mean():.4f} ± {cv_scores.std():.4f}",
        "Test ROC-AUC": round(test_auc, 4),
        "P/R/F1 (@0.50)": f"{p_05:.2f} / {r_05:.2f} / {f1_05:.2f}",
        "P/R/F1 (@0.15)": f"{p_t:.2f} / {r_t:.2f} / {f1_t:.2f}",
        "Log-Loss": round(ll, 4),
        "Brier Score": round(bs, 4),
    })
    
    if "Lasso" in name:
        coefs = pipe.named_steps["model"].coef_[0]
        zeroed = np.sum(coefs == 0)
        print(f"  -> Lasso zeroed out {zeroed} / {len(coefs)} features.")
        
    if test_auc > best_auc:
        best_auc = test_auc
        best_model_name = name
        best_pipe = pipe
        
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    ax1.plot(fpr, tpr, label=f"{name} (AUC={test_auc:.3f})")
    
    prec, rec, _ = precision_recall_curve(y_test, y_prob)
    ax2.plot(rec, prec, label=name)

ax1.plot([0, 1], [0, 1], "k--")
ax1.set_title("Combined ROC Curves")
ax1.set_xlabel("False Positive Rate")
ax1.set_ylabel("True Positive Rate")
ax1.legend(fontsize=8)

ax2.set_title("Combined Precision-Recall Curves")
ax2.set_xlabel("Recall")
ax2.set_ylabel("Precision")
ax2.legend(fontsize=8)

plt.tight_layout()
plt.savefig("reports/fig_roc_pr_curves.png", dpi=150)
plt.close()

results_df = pd.DataFrame(results)
results_df.to_csv("reports/model_comparison.csv", index=False)
print("\n=== MODEL COMPARISON TABLE ===")
print(results_df.to_string(index=False))

# Save best model for Streamlit
joblib.dump(best_pipe, "models/best_model.joblib")
print(f"\nSaved best model ({best_model_name}) to models/best_model.joblib")
