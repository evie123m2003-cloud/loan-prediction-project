import pandas as pd
import streamlit as st
import os
import joblib


######################## TO RUN:
# 1 INSTALL STREAMLIT
# 2 streamlit run demo_main.py

st.set_page_config(
    page_title="Loan Approval Checker",
    page_icon="🏦",
    layout="centered"
)

# Title
st.title("🏦 Loan Approval Checker")

MODEL_PATH = "loan_model.pk1"

# If model missing -> show waiting message and stop
# if not os.path.exists(MODEL_PATH):
#     st.warning("The system is initializing, please wait")
#     st.error("The model file was not found. Please train the model and save it before running the app.")
#     st.stop()


if not os.path.exists(MODEL_PATH):
    st.warning("The system is initializing, please wait")
    st.error("The model file was not found. Please train the model and save it before running the app.")

@st.cache_resource
def load_model(path: str):
   return joblib.load(path)
model = load_model(MODEL_PATH)

# ---- Input form (screenshot-friendly UI) ----
with st.form("loan_form"):
    st.subheader("Loan Application Details")

    applicant_income = st.number_input(
        "Applicant Income (monthly)",
        min_value=0.0,
        value=5000.0,
        step=100.0
    )

    coapplicant_income = st.number_input(
        "Coapplicant Income (monthly)",
        min_value=0.0,
        value=0.0,
        step=100.0
    )

    loan_amount = st.number_input(
        "Requested Loan Amount",
        min_value=0.0,
        value=150.0,
        step=10.0
    )

    loan_term = st.number_input(
        "Loan Term (months)",
        min_value=1.0,
        value=360.0,
        step=12.0
    )

    credit_history = st.selectbox(
        "Credit History",
        options=[1, 0],
        index=0,
        format_func=lambda x: "Exists (1)" if x == 1 else "Does not exist (0)"
    )
    Education = st.selectbox(
       "Education",
       options=["Graduate", "Not Graduate"],
       index=0
   )

    submitted = st.form_submit_button("Check Loan Eligibility")


# Runs only after clicking the button
if submitted:

    # IMPORTANT:
    # Column names must exactly match those used during model training
    X = pd.DataFrame([{
        "ApplicantIncome": float(applicant_income),
        "CoapplicantIncome": float(coapplicant_income),
        "LoanAmount": float(loan_amount),
        "Loan_Amount_Term": float(loan_term),
        "Credit_History": int(credit_history),
        "Education": Education

    }])
    print(X)
    total_income = float(applicant_income) + float(coapplicant_income)

    # אם אין היסטוריית אשראי + הכנסה נמוכה -> דחייה אוטומטית
    if int(credit_history) == 0 and total_income < 3000:
        st.error("❌ Loan not approved (Low income and no credit history)")
    else:
        pred = model.predict(X)[0]
        if pred == "Y":
            st.success("✅ Loan Approved")
        else:
            st.error("❌ Loan not approved")
