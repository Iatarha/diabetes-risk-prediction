import streamlit as st
import numpy as np
import pandas as pd
import joblib
import plotly.graph_objects as go
import os
from datetime import datetime

# ------------------------------
# Page Config
# ------------------------------
st.set_page_config(
    page_title="Diabetes Risk Prediction",
    page_icon="🩺",
    layout="centered"
)

st.title("🩺 Diabetes Risk Prediction System")
st.markdown("""
Production-ready Diabetes Risk Model  
Optimized for **medical safety (high recall)** using F2-score tuning  
Includes probability calibration (Isotonic Regression)
""")

# ------------------------------
# Load Model
# ------------------------------
@st.cache_resource
def load_model():
    return joblib.load("model/calibrated_model.pkl")

model = load_model()

# ------------------------------
# Monitoring logger
# ------------------------------
def log_prediction(input_data, probability, prediction, threshold):

    log_entry = pd.DataFrame([input_data.copy()])

    # Metadata columns
    log_entry["predicted_probability"] = probability
    log_entry["prediction"] = prediction
    log_entry["threshold"] = threshold
    log_entry["timestamp"] = datetime.now()

    log_file = "logs/prediction_logs.csv"

    # Create log folder if it does not exist
    os.makedirs("logs", exist_ok = True)

    if os.path.exists(log_file):
        log_entry.to_csv(log_file, mode = 'a', header = False, index = False)
    else:
        log_entry.to_csv(log_file, mode = 'w', header = True, index = False)


# Medical-safe threshold
THRESHOLD = 0.20

# ------------------------------
# Tabs
# ------------------------------
tab1, tab2 = st.tabs(["🔍 Single Prediction", "📂 Batch Prediction"])

# =====================================================
# 🔍 SINGLE PATIENT PREDICTION
# =====================================================
with tab1:

    st.header("Patient Information")

    age = st.number_input("Age", 18, 100, 45)
    gender = st.selectbox("Gender", ["M", "F"])
    bmi = st.number_input("BMI", 10.0, 60.0, 28.0)

    urea = st.number_input("Urea", 0.0, 20.0, 5.0)
    cr = st.number_input("Creatinine (Cr)", 0.0, 500.0, 80.0)
    chol = st.number_input("Cholesterol", 0.0, 20.0, 5.0)
    tg = st.number_input("Triglycerides (TG)", 0.0, 20.0, 1.5)
    hdl = st.number_input("HDL", 0.0, 5.0, 1.2)
    ldl = st.number_input("LDL", 0.0, 10.0, 2.5)
    vldl = st.number_input("VLDL", 0.0, 10.0, 0.5)

    # ------------------------------
    # Input Validation Warnings
    # ------------------------------
    if bmi > 40:
        st.warning("⚠️ BMI is in severe obesity range.")

    if chol > 6:
        st.warning("⚠️ High cholesterol detected.")

    if tg > 2.5:
        st.warning("⚠️ Elevated triglycerides.")

    if st.button("Predict Risk"):

        input_df = pd.DataFrame([{
            "AGE": age,
            "Gender": gender,
            "BMI": bmi,
            "Urea": urea,
            "Cr": cr,
            "Chol": chol,
            "TG": tg,
            "HDL": hdl,
            "LDL": ldl,
            "VLDL": vldl
        }])

        probability = model.predict_proba(input_df)[0][1]
        prediction = int(probability >= THRESHOLD)

        log_prediction(
            input_df.iloc[0].to_dict(),
            probability, prediction, THRESHOLD
        )

        st.subheader("Prediction Result")

        st.write(f"**Predicted Probability:** {probability:.2%}")
        st.write(f"**Decision Threshold:** {THRESHOLD}")

        # ------------------------------
        # Probability Gauge
        # ------------------------------
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=probability * 100,
            title={'text': "Diabetes Risk (%)"},
            gauge={
                'axis': {'range': [0, 100]},
                'steps': [
                    {'range': [0, 30], 'color': "lightgreen"},
                    {'range': [30, 60], 'color': "yellow"},
                    {'range': [60, 100], 'color': "red"}
                ],
                'threshold': {
                    'line': {'color': "black", 'width': 4},
                    'thickness': 0.75,
                    'value': THRESHOLD * 100
                }
            }
        ))

        st.plotly_chart(fig, use_container_width=True)

        # ------------------------------
        # Human Readable Output
        # ------------------------------
        if prediction == 1:
            st.error("⚠️ High Risk of Diabetes Detected")
            st.markdown("""
            **Recommended Action:**
            - Clinical follow-up
            - HbA1c testing
            - Lifestyle intervention
            """)
        else:
            st.success("✅ Low Risk of Diabetes")
            st.markdown("""
            **Recommended Action:**
            - Maintain healthy lifestyle
            - Routine monitoring
            """)

# =====================================================
# 📂 BATCH PREDICTION
# =====================================================
with tab2:

    st.header("Batch CSV Prediction")

    st.markdown("""
    Upload a CSV file with the following columns:

    AGE, Gender, BMI, Urea, Cr, Chol, TG, HDL, LDL, VLDL
    """)

    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])

    if uploaded_file is not None:
        batch_df = pd.read_csv(uploaded_file)

        st.subheader("Preview")
        st.dataframe(batch_df.head())

        if st.button("Run Batch Prediction"):

            probabilities = model.predict_proba(batch_df)[:, 1]
            predictions = (probabilities >= THRESHOLD).astype(int)

            batch_df["Diabetes_Probability"] = probabilities
            batch_df["Diabetes_Prediction"] = predictions

            # Logging batch predictions
            for i in range(len(batch_df)):
                log_prediction(
                    batch_df.iloc[i].to_dict(),
                    probabilities[i],
                    prediction[i],
                    THRESHOLD
                )

            st.subheader("Results")
            st.dataframe(batch_df)

            csv = batch_df.to_csv(index=False).encode("utf-8")

            st.download_button(
                label="Download Results CSV",
                data=csv,
                file_name="diabetes_predictions.csv",
                mime="text/csv"
            )

# ------------------------------
# Footer
# ------------------------------
st.markdown("---")
st.markdown("""
**Model Specifications**
- Random Forest (Class Weighted)
- Probability Calibration: Isotonic Regression
- Optimized for Recall (F2-score)
- Custom Decision Threshold: 0.20
""")