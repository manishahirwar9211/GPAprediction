import streamlit as st
import pandas as pd
import joblib
import numpy as np

# Load model and scaler
model = joblib.load('model.pkl')
scaler = joblib.load('scaler.pkl')

st.set_page_config(page_title="Student GPA Predictor")
st.title("🎓 Student GPA Prediction System")

st.subheader("Enter All 13 Student Metrics")

col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", 15, 18, 16)
    gender = st.selectbox("Gender (0:Male, 1:Female)", [0, 1])
    ethnicity = st.selectbox("Ethnicity (0-4)", [0, 1, 2, 3, 4])
    parent_edu = st.selectbox("Parental Education (0-4)", [0, 1, 2, 3, 4])
    study_time = st.number_input("Weekly Study Time", 0, 20, 10)
    absences = st.number_input("Absences", 0, 30, 5)
    tutoring = st.selectbox("Tutoring (0:No, 1:Yes)", [0, 1])

with col2:
    parent_env = st.selectbox("Parental Support (0-4)", [0, 1, 2, 3, 4])
    extracurricular = st.selectbox("Extracurricular (0:No, 1:Yes)", [0, 1])
    sports = st.selectbox("Sports (0:No, 1:Yes)", [0, 1])
    music = st.selectbox("Music (0:No, 1:Yes)", [0, 1])
    volunteer = st.selectbox("Volunteering (0:No, 1:Yes)", [0, 1])
    # IMPORTANT: Ensure this 13th feature matches your specific CSV column
    extra_field = st.number_input("Additional Metric (e.g., Sleep)", 0, 24, 8) 

if st.button("Predict GPA"):
    # The list below MUST have exactly 13 items in the EXACT order of your CSV
    features = [
        age, gender, ethnicity, parent_edu, study_time, 
        absences, tutoring, parent_env, extracurricular, 
        sports, music, volunteer, extra_field
    ]
    
    input_data = np.array([features])
    
    # This will now work because input_data has 13 features
    scaled_data = scaler.transform(input_data)
    prediction = model.predict(scaled_data)
    
    st.success(f"### Predicted GPA: {prediction[0]:.2f}")

