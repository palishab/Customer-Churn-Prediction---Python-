#gender -> 1 female 0 male
#churn -> 1 yes 0 no
#scaler exported as scaler.pkl
# model exported as model.pkl
# order of X  is age, gender, tenure, monthlycharges

import streamlit as st
import joblib
import numpy as np

# Load scaler and model
scaler = joblib.load("scaler.pkl")
model = joblib.load("model.pkl")


st.title("Churn Prediction App")

st.divider()
st.write("Please enter values and hit the predict button for getting a prediction")
st.divider()

age = st.number_input("Enter age", min_value=10, max_value=100, value=30, key="age_input")

tenure = st.number_input("Enter Tenure", min_value=0, max_value=130, value=10, key="tenure_input")

monthlycharge = st.number_input("Enter monthly charge", min_value=30, max_value=150, key="monthly_input")

gender = st.selectbox("Enter the gender", ["male", "female"], key="gender_1")

st.divider()

predictbutton = st.button("Predict")
st.divider()
if predictbutton:

    gender_selected = 1 if gender.lower() == "female" else 0
    X = np.array([[age, gender_selected, tenure, monthlycharge]])
    X_array = scaler.transform(X)
    prediction = model.predict(X_array)[0]
    predicted = "Churn" if prediction == 1 else "Not Churn"
    st.balloons()
    st.write(f"Predicted: {predicted}")
else:
    st.write("Please enter the values and use predict button")
