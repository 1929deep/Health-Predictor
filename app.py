import streamlit as st
import pickle
import numpy as np

# Load the saved model
model = pickle.load(open('diabetes_model.py', 'rb'))

st.title("🚀 Industry-Level Health Predictor")

with st.container():
    st.write("Enter patient details to get instant AI analysis.")
    age = st.number_input("Age", 1, 100, 25)
    glucose = st.number_input("Glucose Level", 0, 300, 120)
    bmi = st.number_input("BMI Index", 0.0, 70.0, 25.0)
    # Add other inputs as per your model...

    if st.button("Predict Now"):
        # Making prediction
        features = np.array([[0, glucose, 0, 0, 0, bmi, 0, age]]) # Placeholder for other features
        prediction = model.predict(features)
        
        if prediction[0] == 1:
            st.error("High Risk: Please consult a doctor.")
        else:
            st.success("Low Risk: You are healthy!")