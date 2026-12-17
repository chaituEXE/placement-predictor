
import streamlit as st
import pickle
import numpy as np

# Load the saved model and scaler
with open('model.pkl', 'rb') as file:
    model = pickle.load(file)

with open('scaler.pkl', 'rb') as file:
    scaler = pickle.load(file)


# Website title
st.title("Student Placement Predictor")

st.write(
    "Enter your CGPA and IQ to predict placement."
)

# User inputs
cgpa = st.number_input(
    "Enter your CGPA",
    min_value=0.0,
    max_value=10.0,
    value=7.0,
    step=0.1
)

iq = st.number_input(
    "Enter your IQ",
    min_value=50,
    max_value=200,
    value=120
)

# Prediction button
if st.button("Predict Placement"):

    # Prepare input in the same feature order
    input_data = np.array([[cgpa, iq]])

    # Apply the original scaling
    scaled_input = scaler.transform(input_data)

    # Make prediction
    prediction = model.predict(scaled_input)

    # Display result
    if prediction[0] == 1:
        st.success("Congratulations! Placement predicted.")
    else:
        st.error("Placement not predicted.")

    # Display probability
    probability = model.predict_proba(scaled_input)

    st.write(
        f"Placement probability: {probability[0][1]*100:.2f}%"
    )
