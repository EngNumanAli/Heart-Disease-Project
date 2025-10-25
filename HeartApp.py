import streamlit as st
import numpy as np
import pickle

# Load saved model
model = pickle.load(open(r'C:\Users\SR Laptop\Desktop\Heart Disease Project\heart_model.pkl', 'rb'))

# Page config
st.set_page_config(page_title="Heart Disease Prediction", page_icon="❤️", layout="centered")
st.title("❤️ Heart Disease Prediction App")
st.write("This app predicts the likelihood of heart disease based on patient data using a trained Logistic Regression model.")

# Input fields
st.header("Enter Patient Information:")

age = st.number_input("Age", min_value=1, max_value=120, value=45)
sex = st.selectbox("Sex", ("Male", "Female"))
cp = st.selectbox("Chest Pain Type (0–3)", [0, 1, 2, 3])
chol= st.number_input("Serum Cholesterol (mg/dl)", min_value=100, max_value=600, value=200)
fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", [0, 1])
thalach = st.number_input("Maximum Heart Rate Achieved", min_value=60, max_value=220, value=150)
exang = st.selectbox("Exercise Induced Angina (1 = Yes, 0 = No)", [0, 1])
oldpeak = st.number_input("Oldpeak (ST depression)", min_value=0.0, max_value=6.0, value=1.0)
slope = st.selectbox("ST Slope (0–2)", [0, 1, 2])

# Convert categorical inputs to numeric
sex = 1 if sex == "Male" else 0

# Create input array in correct column order
input_data = np.array([[age, sex, cp, chol, fbs,thalach, exang, oldpeak, slope]])

# Prediction buttonconda init powershell

if st.button("🔍 Predict Heart Disease Risk"):
    prediction = model.predict(input_data)
    probability = model.predict_proba(input_data)[0][1] * 100

    if prediction[0] == 1:
        st.error(f"🚨 High Risk of Heart Disease! (Probability: {probability:.2f}%)")
    else:
        st.success(f"✅ Low Risk of Heart Disease. (Probability: {probability:.2f}%)")

st.write("---")
st.caption("Built with ❤️ using Streamlit and Logistic Regression")
