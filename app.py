import os
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix
)

st.set_page_config(page_title="Heart Disease Risk Predictor", layout="wide")

st.title("Heart Disease Risk Prediction")
st.caption(
    "CIE Activity-6 Deployment | Pranav Ramesh Shewale (AD3374) | "
    "Regression and Classification Algorithms (T.Y. B.Tech AI & DS, Zeal College of Engineering and Research, Pune)"
)

FEATURE_COLS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal"
]

@st.cache_resource
def load_artifacts():
    model = joblib.load("logistic_regression_model.joblib")
    scaler = joblib.load("scaler.joblib")
    return model, scaler

model, scaler = load_artifacts()

# --- 1. Interactive Patient Prediction ---
st.header("1. Predict Patient Risk")

with st.form("patient_form"):
    col1, col2, col3 = st.columns(3)

    with col1:
        age = st.number_input("Age (years)", min_value=1, max_value=120, value=52)
        sex = st.selectbox(
            "Sex",
            options=[1, 0],
            format_func=lambda x: "Male (1)" if x == 1 else "Female (0)"
        )
        cp = st.selectbox(
            "Chest Pain Type (cp)",
            options=[0, 1, 2, 3],
            format_func=lambda x: {
                0: "0: Typical Angina",
                1: "1: Atypical Angina",
                2: "2: Non-anginal Pain",
                3: "3: Asymptomatic"
            }[x]
        )
        trestbps = st.number_input("Resting Blood Pressure (mm Hg)", min_value=50, max_value=250, value=125)
        chol = st.number_input("Serum Cholesterol (mg/dl)", min_value=100, max_value=600, value=212)

    with col2:
        fbs = st.selectbox(
            "Fasting Blood Sugar > 120 mg/dl (fbs)",
            options=[0, 1],
            format_func=lambda x: "Yes (1)" if x == 1 else "No (0)"
        )
        restecg = st.selectbox("Resting ECG Results (restecg)", options=[0, 1, 2], index=1)
        thalach = st.number_input("Max Heart Rate Achieved (thalach)", min_value=50, max_value=250, value=168)
        exang = st.selectbox(
            "Exercise-Induced Angina (exang)",
            options=[0, 1],
            format_func=lambda x: "Yes (1)" if x == 1 else "No (0)"
        )

    with col3:
        oldpeak = st.number_input("ST Depression (oldpeak)", min_value=0.0, max_value=10.0, value=1.0, step=0.1)
        slope = st.selectbox("Slope of Peak Exercise ST Segment", options=[0, 1, 2], index=2)
        ca = st.selectbox("Major Vessels Colored by Fluoroscopy (ca)", options=[0, 1, 2, 3, 4], index=2)
        thal = st.selectbox("Thalassemia (thal)", options=[0, 1, 2, 3], index=3)

    submitted = st.form_submit_button("Predict Risk")

if submitted:
    sample_patient = pd.DataFrame(
        [[age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal]],
        columns=FEATURE_COLS
    )
    sample_scaled = scaler.transform(sample_patient)
    pred = model.predict(sample_scaled)[0]
    prob = model.predict_proba(sample_scaled)[0][1]

    if pred == 1:
        st.error(f"**Prediction:** Heart Disease  |  **Probability Score:** {prob * 100:.2f}%")
    else:
        st.success(f"**Prediction:** No Heart Disease  |  **Probability Score:** {prob * 100:.2f}%")

st.divider()

# --- 2. Feature Importance / Odds Ratios (Directly from saved model) ---
st.header("2. Feature Importance & Odds Ratios")
coefficients = pd.DataFrame({
    "Feature": FEATURE_COLS,
    "Coefficient": model.coef_[0],
    "Odds Ratio": np.exp(model.coef_[0])
}).sort_values(by="Coefficient", ascending=False)

fig_coef, ax_coef = plt.subplots(figsize=(10, 4.5))
sns.barplot(
    x="Coefficient",
    y="Feature",
    data=coefficients,
    hue="Feature",
    palette="coolwarm",
    legend=False,
    ax=ax_coef
)
ax_coef.set_title("Logistic Regression Feature Coefficients")
plt.tight_layout()
st.pyplot(fig_coef)

st.dataframe(coefficients, use_container_width=True, hide_index=True)

# --- 3. Evaluation Metrics & Confusion Matrix (Shown if heart.csv is in repo) ---
if os.path.exists("heart.csv"):
    st.divider()
    st.header("3. Model Evaluation Metrics & Confusion Matrix")

    df = pd.read_csv("heart.csv").drop_duplicates()
    X = df.drop(columns=["target"])
    y = df["target"]
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    X_test_scaled = scaler.transform(X_test)
    y_pred = model.predict(X_test_scaled)
    y_prob = model.predict_proba(X_test_scaled)[:, 1]

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Accuracy", f"{accuracy_score(y_test, y_pred) * 100:.2f}%")
    m2.metric("Precision", f"{precision_score(y_test, y_pred) * 100:.2f}%")
    m3.metric("Recall", f"{recall_score(y_test, y_pred) * 100:.2f}%")
    m4.metric("F1-Score", f"{f1_score(y_test, y_pred) * 100:.2f}%")
    m5.metric("ROC-AUC", f"{roc_auc_score(y_test, y_prob):.4f}")

    fig_cm, ax_cm = plt.subplots(figsize=(6, 4.5))
    sns.heatmap(
        confusion_matrix(y_test, y_pred),
        annot=True, fmt="d", cmap="Blues", ax=ax_cm,
        xticklabels=["No Heart Disease", "Heart Disease"],
        yticklabels=["No Heart Disease", "Heart Disease"]
    )
    ax_cm.set_title("Confusion Matrix")
    ax_cm.set_xlabel("Predicted Label")
    ax_cm.set_ylabel("True Label")
    plt.tight_layout()
    st.pyplot(fig_cm)

st.caption("Disclaimer: Educational coursework project using the UCI Cleveland Heart Disease dataset. Not for clinical diagnosis.")
