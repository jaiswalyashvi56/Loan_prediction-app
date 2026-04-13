import streamlit as st
import pandas as pd
import pickle as pk

# Load model and scaler
model = pk.load(open('model.pkl', 'rb'))
scaler = pk.load(open('scaler.pkl', 'rb'))

st.header("Loan Prediction App")

# User inputs
no_of_dep = st.slider('Choose number of dependents', 0, 5)

grad = st.selectbox('Choose Education', ['Graduated', 'Not Graduated'])
self_emp = st.selectbox('Self Employed?', ['Yes', 'No'])

Annual_Income = st.slider('Choose annual income', 0, 10000000)
Loan_Amount = st.slider('Choose Loan Amount', 0, 1000000)
Loan_Duration = st.slider('Choose Loan Duration (years)', 1, 30)
cibil = st.slider('Choose CIBIL score', 300, 900)
Assets = st.slider('Choose Total Assets', 0, 10000000)
commercial_assets = st.slider('Commercial Assets Value', 0, 10000000)
luxury_assets = st.slider('Luxury Assets Value', 0, 10000000)
residential_assets = st.slider('Residential Assets Value', 0, 10000000)


# Encoding categorical values
grad_s = 0 if grad == 'Graduated' else 1
emp_s = 1 if self_emp == 'Yes' else 0

# Prediction
if st.button("Predict"):

    pred_data = pd.DataFrame([[ 
    no_of_dep,
    grad_s,
    emp_s,
    Annual_Income,
    Loan_Amount,
    Loan_Duration,
    cibil,
    Assets,
    commercial_assets,
    luxury_assets,
    residential_assets
]], columns=[
    'no_of_dependents',
    'education',
    'self_employed',
    'income_annum',
    'loan_amount',
    'loan_term',
    'cibil_score',
    'Assets',
    'commercial_assets_value',
    'luxury_assets_value',
    'residential_assets_value'
])
   #reorder columns exactly as training
    pred_data = pred_data[scaler.feature_names_in_]

    # Scale data
    pred_data = scaler.transform(pred_data)

    # Predict
    prediction = model.predict(pred_data)

    if prediction[0] == 1:
        st.success("✅ Loan is Approved")
    else:
        st.error("❌ Loan is Rejected")
