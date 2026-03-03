import joblib
import pandas as pd

OPTIMAL_THRESHOLD = 0.20

def load_model(model_path = "models/diabetes_model.pkl"):
    return joblib.load(model_path)

def predict_diabetes_risk(model, input_df, threshold = OPTIMAL_THRESHOLD):
    probability = model.predict_proba(input_df)[:, 1]
    prediction = (probability >= threshold).astype(int)

    risk_label = [
        "High Risk (Likely diabetic)" if p == 1
        else "Low Risk (likely non-diabetic)"
        for p in prediction
    ]

    return {
        "probability": probability,
        "prediction": prediction,
        "risk_label": risk_label
    }