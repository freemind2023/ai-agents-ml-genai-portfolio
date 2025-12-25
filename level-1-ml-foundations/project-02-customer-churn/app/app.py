import streamlit as st
import joblib
import numpy as np
from pathlib import Path

# Resolve paths safely
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR.parent / "model"

# Load trained model and scaler
model = joblib.load(MODEL_DIR / "churn_model.pkl")
scaler = joblib.load(MODEL_DIR / "scaler.pkl")

# App UI
st.title("Customer Churn Predictor")
st.write("Predict whether a customer is likely to churn.")

# User inputs
tenure = st.number_input("Tenure (months)", min_value=0, max_value=100, value=12)
monthly_charges = st.number_input("Monthly Charges", min_value=0.0, value=70.0)
total_charges = st.number_input("Total Charges", min_value=0.0, value=800.0)

contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
payment_method = st.selectbox(
    "Payment Method",
    [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)"
    ]
)

def encode_inputs():
    """
    Encode inputs into the same numeric format the model expects.
    This mapping matches the training logic approximately.
    """
    x = np.zeros(30)

    # Numeric features
    x[0] = tenure
    x[1] = monthly_charges
    x[2] = total_charges

    # Contract encoding
    if contract == "One year":
        x[3] = 1
    elif contract == "Two year":
        x[4] = 1

    # Internet service encoding
    if internet_service == "Fiber optic":
        x[5] = 1
    elif internet_service == "No":
        x[6] = 1

    # Payment method encoding
    if payment_method == "Electronic check":
        x[7] = 1
    elif payment_method == "Mailed check":
        x[8] = 1
    elif payment_method == "Bank transfer (automatic)":
        x[9] = 1
    elif payment_method == "Credit card (automatic)":
        x[10] = 1

    return x.reshape(1, -1)

# Prediction button
if st.button("Predict Churn"):
    input_data = encode_inputs()
    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)[0]

    if prediction == 1:
        st.error("⚠️ This customer is likely to churn.")
    else:
        st.success("✅ This customer is not likely to churn.")
