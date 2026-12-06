from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "model" / "student_performance_model.pkl"

st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="centered"
)

st.title("🎓 Student Performance Predictor")

st.write(
    "An AI-powered application that estimates a student's "
    "final mathematics grade using academic and background information."
)

if not MODEL_PATH.exists():
    st.error("Trained model not found. Please run train.py first.")
    st.stop()

model = joblib.load(MODEL_PATH)

st.subheader("Enter Student Information")

with st.form("student_form"):

    col1, col2 = st.columns(2)

    with col1:
        age = st.slider("Age", 15, 22, 17)

        sex = st.selectbox("Gender", ["F", "M"])

        studytime = st.selectbox(
            "Weekly Study Time",
            [1, 2, 3, 4],
            format_func=lambda x: {
                1: "Less than 2 hours",
                2: "2-5 hours",
                3: "5-10 hours",
                4: "More than 10 hours"
            }[x]
        )

        failures = st.selectbox(
            "Previous Class Failures", [0, 1, 2, 3]
        )

        absences = st.number_input(
            "Recorded Absences", 0, 100, 4
        )

    with col2:

        schoolsup = st.selectbox(
            "Extra School Support", ["yes", "no"]
        )

        famsup = st.selectbox(
            "Family Support", ["yes", "no"]
        )

        internet = st.selectbox(
            "Internet Access", ["yes", "no"]
        )

        g1 = st.slider("First Period Grade", 0, 20, 10)

        g2 = st.slider("Second Period Grade", 0, 20, 11)

    submitted = st.form_submit_button(
        "Predict Final Grade"
    )

if submitted:

    student = pd.DataFrame([{
        "age": age,
        "sex": sex,
        "studytime": studytime,
        "failures": failures,
        "absences": absences,
        "schoolsup": schoolsup,
        "famsup": famsup,
        "internet": internet,
        "G1": g1,
        "G2": g2
    }])

    prediction = float(model.predict(student)[0])

    prediction = max(0.0, min(20.0, prediction))

    st.success("Prediction Generated Successfully!")

    st.metric(
        "Estimated Final Grade",
        f"{prediction:.1f} / 20"
    )

    st.info(
        "This is an educational machine-learning estimate "
        "based on historical student data. It is not a "
        "reliable judgment of a student's ability or future."
    )

st.divider()

st.caption(
    "Dataset: UCI Student Performance Dataset | "
    "Algorithm: Random Forest Regression"
)