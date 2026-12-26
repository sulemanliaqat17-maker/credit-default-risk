"""Home Credit default risk: live prediction demo."""

import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(page_title="Loan Default Risk Predictor", layout="centered")

st.title("Home Credit Default Risk Predictor")
st.write("Simple demo app using our trained Data Science pipeline.")
#using decorator
@st.cache_resource
def load_model():
    return joblib.load("models/best_model.joblib")

model = load_model()

st.subheader("Enter Applicant Details")
col1, col2 = st.columns(2)

with col1:
    age_years = st.number_input("Age (Years)", min_value=18, max_value=80, value=35)
    income = st.number_input("Annual Income", min_value=10000, max_value=5000000, value=150000, step=5000)
    credit = st.number_input("Loan Amount (Credit)", min_value=10000, max_value=5000000, value=450000, step=10000)

with col2:
    annuity = st.number_input("Loan Annuity (Installment)", min_value=1000, max_value=500000, value=25000, step=1000)
    emp_years = st.number_input("Years Employed", min_value=0, max_value=50, value=5)
    fam_members = st.number_input("Family Members", min_value=1, max_value=15, value=2)

if st.button("Predict Default Risk"):
    # Build a single-row df
    expected_cols = model.feature_names_in_
    input_df = pd.DataFrame(columns=expected_cols, index=[0])
    input_df[:] = np.nan

    # taking user data
    input_df["AMT_INCOME_TOTAL"] = income
    input_df["AMT_CREDIT"] = credit
    input_df["AMT_ANNUITY"] = annuity
    input_df["CNT_FAM_MEMBERS"] = fam_members
    input_df["AGE_YEARS"] = age_years
    input_df["DAYS_BIRTH"] = -age_years * 365.25
    input_df["DAYS_EMPLOYED_YEARS"] = emp_years
    input_df["DAYS_EMPLOYED"] = -emp_years * 365.25
    input_df["DAYS_EMPLOYED_ANOM"] = 0

    
    input_df["CREDIT_INCOME_RATIO"] = credit / (income + 1)
    input_df["ANNUITY_INCOME_RATIO"] = annuity / (income + 1)
    input_df["CREDIT_TERM"] = annuity / (credit + 1)
    input_df["DAYS_EMPLOYED_PERCENT"] = emp_years / (age_years + 1)
    input_df["INCOME_PER_PERSON"] = income / (fam_members + 1)

    prob = model.predict_proba(input_df)[0][1]
    st.markdown("---")
    st.metric("Predicted Default Probability", f"{prob * 100:.2f}%")
    if prob >= 0.15:
        st.error("High Risk: Applicant may face payment difficulties (TARGET = 1).")
    else:
        st.success("Low Risk: Applicant is likely to repay on time (TARGET = 0).")
