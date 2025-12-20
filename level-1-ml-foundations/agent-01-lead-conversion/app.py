import streamlit as st
import pandas as pd
from sklearn.linear_model import LogisticRegression

# -----------------------------
# Title
# -----------------------------
st.title("Lead Conversion Predictor")
st.write("Predict whether a marketing lead will convert")

# -----------------------------
# Sample training data
# -----------------------------
data = {
    "age": [22, 35, 26, 45, 52, 23, 40, 36, 28, 50],
    "income": [15000, 40000, 20000, 60000, 70000, 18000, 50000, 45000, 25000, 65000],
    "website_visits": [2, 8, 3, 10, 12, 1, 9, 7, 4, 11],
    "time_spent": [3, 12, 5, 15, 18, 2, 14, 11, 6, 16],
    "converted": [0, 1, 0, 1, 1, 0, 1, 1, 0, 1]
}

df = pd.DataFrame(data)

X = df.drop("converted", axis=1)
y = df["converted"]

# -----------------------------
# Train model
# -----------------------------
model = LogisticRegression(max_iter=1000)
model.fit(X, y)

# -----------------------------
# User Inputs
# -----------------------------
st.subheader("Enter Lead Details")

age = st.number_input("Age", min_value=18, max_value=70, value=30)
income = st.number_input("Income", min_value=10000, max_value=100000, value=40000)
website_visits = st.number_input("Website Visits", min_value=0, max_value=50, value=5)
time_spent = st.number_input("Time Spent on Website (minutes)", min_value=0, max_value=60, value=10)

# -----------------------------
# Prediction
# -----------------------------
if st.button("Predict Conversion"):
    input_data = [[age, income, website_visits, time_spent]]
    prediction = model.predict(input_data)

    if prediction[0] == 1:
        st.success("✅ This lead is likely to CONVERT")
    else:
        st.error("❌ This lead is NOT likely to convert")
