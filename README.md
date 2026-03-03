DIABETES RISK PREDICTION SYSTEM

📌 Project Summary

This project develops a clinically-informed diabetes risk prediction system using machine learning. Starting from exploratory data analysis, the workflow addresses data leakage, class imbalance, probability calibration, and medically safe threshold tuning. The final model acieves strong ROC-AUC performance while prioritizing recall using F2-score optimization to reduce false negatives in a medical context. The solution is deployed via a Streamlit application with logging and CI validation to stimulate real-world deployment practices.

🎯 Objectives

Predict diabetes risk using clinical biomarkers

Handle class imbalance effectively

Avoid data leakage

Calibrate predicted probabilities

Optimize classification threshold for medical safety

Deploy a usable web application

Implement basic CI testing and logging


📊 Dataset Overview

Features include:

Age

BMI

Cholesterol profile (HDL, LDL, VLDL, TG)

Creatinine

Urea

HbA1c (investigated for leakage)

Gender

Target:

Binary classification (Diabetic vs Non-Diabetic)

🔍 Key Methodological Decisions

1️⃣ Data Leakage Investigation

HbA1c was tested for leakage behavior due to diagnostic threshold overlap. Models were evaluated both with and without HbA1c to validate robustness.

2️⃣ Class Imbalance Handling

Compared:

Baseline Random Forest

Class-weighted model

SMOTE oversampling

Class-weighted modeling provided stable improvements without synthetic data distortion.

3️⃣ Probability Calibration

Applied isotonic calibration using cross-validation to improve probability reliability.

Result:

Uncalibrated ROC-AUC: 0.9929

Calibrated ROC-AUC: 0.9943

4️⃣ Threshold Optimization for Medical Safety

Rather than default 0.5, threshold tuned using F2-score to prioritize recall and reduce false negatives.

Optimal threshold selected: ~0.40

📈 Model Performance

ROC-AUC ≈ 0.99+

Strong recall for positive class

F2-score optimized decision boundary

Balanced precision-recall trade-off for clinical safety

🧠 Explainability

SHAP used for feature importance analysis

BMI and HbA1c identified as strong contributors

Interpretability included to simulate responsible ML usage 


🚀 Deployment

A Streamlit application allows:

Manual patient input prediction

Batch CSV upload prediction

Probability visualization

Threshold-adjusted classification

Prediction logging for monitoring

Run locally:

streamlit run app.py


🛠️ CI Integration

GitHub Actions pipeline:

Installs dependencies

Validates model artifact existence

Runs basic tests to ensure model loads successfully


🧪 Technologies Used

Python

scikit-learn

SHAP

Streamlit

GitHub Actions (CI)

Pandas / NumPy

📌 Key Takeaways

Model evaluation must go beyond accuracy

Calibration matters in medical prediction

Threshold tuning significantly impacts real-world outcomes

Deployment considerations influence modeling decisions

Responsible ML requires interpretability and monitoring