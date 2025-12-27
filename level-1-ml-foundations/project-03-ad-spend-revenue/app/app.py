import streamlit as st
import joblib
import numpy as np
from pathlib import Path

# Resolve paths
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR.parent / "model"

# Load model
model = joblib.load(MODEL_DIR / "ad_spend_model.pkl")

st.title("Ad Spend vs Revenue Predictor")
st.write("Enter your advertising spend to estimate expected revenue.")

# User inputs
google = st.number_input("Google Ads Spend", min_value=0.0, value=20000.0)
facebook = st.number_input("Facebook Ads Spend", min_value=0.0, value=15000.0)
tv = st.number_input("TV Ads Spend", min_value=0.0, value=30000.0)

if st.button("Predict Revenue"):
    X = np.array([[google, facebook, tv]])
    revenue_pred = model.predict(X)[0]

    st.success(f"Estimated Revenue: ₹{revenue_pred:,.0f}")
