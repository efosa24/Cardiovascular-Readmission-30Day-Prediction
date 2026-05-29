import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

import sys
sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.feature_engineering import engineer_features
from src.explainability import rule_based_reasons

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "best_model.joblib"
METRICS_PATH = PROJECT_ROOT / "reports" / "model_comparison.csv"
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "cardio_cleaned_engineered.csv"

st.set_page_config(
    page_title="CardioReadmit AI",
    page_icon="❤️",
    layout="wide"
)

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_metrics():
    if METRICS_PATH.exists():
        return pd.read_csv(METRICS_PATH)
    return pd.DataFrame()

@st.cache_data
def load_data():
    if DATA_PATH.exists():
        return pd.read_csv(DATA_PATH)
    return pd.DataFrame()

model = load_model()
metrics = load_metrics()
data = load_data()

st.title("CardioReadmit AI: Cardiovascular Hospital Readmission Prediction")
st.write(
    "This dashboard predicts 30-day readmission risk for cardiovascular patients and explains why a patient may be readmitted."
)

tab1, tab2, tab3 = st.tabs(["Patient Prediction", "Model Performance", "Population Insights"])

with tab1:
    st.subheader("Enter Patient Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        age = st.number_input("Age", 18, 100, 70)
        gender = st.selectbox("Gender", ["Male", "Female"])
        ethnicity = st.selectbox("Ethnicity", ["White", "Black", "Hispanic", "Asian", "Other"])
        los = st.number_input("Length of Stay", 1, 60, 5)
        prev_adm = st.number_input("Previous Admissions", 0, 20, 1)

    with col2:
        discharge = st.selectbox("Discharge Disposition", ["Home", "Skilled Nursing Facility", "Rehab", "Transfer", "Other"])
        pulse = st.number_input("Pulse", 30, 180, 80)
        temp = st.number_input("Temperature", 90.0, 110.0, 98.6)
        hr = st.number_input("Heart Rate", 30, 180, 85)
        sys_bp = st.number_input("Systolic BP", 70, 220, 130)

    with col3:
        dia_bp = st.number_input("Diastolic BP", 40, 140, 80)
        resp = st.number_input("Respiratory Rate", 8, 40, 18)
        bun = st.number_input("BUN", 1, 100, 18)
        creat = st.number_input("Creatinine", 0.1, 10.0, 1.0)
        sodium = st.number_input("Sodium", 110, 170, 140)
        hemoglobin = st.number_input("Hemoglobin", 5.0, 20.0, 13.5)
        ntprobnp = st.number_input("NT-proBNP", 0, 20000, 900)
        ef = st.number_input("Ejection Fraction", 5, 80, 50)

    patient = {
        "Age": age,
        "Gender": gender,
        "Ethnicity": ethnicity,
        "Length_of_Stay": los,
        "Previous_Admissions": prev_adm,
        "Discharge_Disposition": discharge,
        "Pulse": pulse,
        "Temperature": temp,
        "Heart_Rate": hr,
        "Systolic_BP": sys_bp,
        "Diastolic_BP": dia_bp,
        "Respiratory_Rate": resp,
        "BUN": bun,
        "Creatinine": creat,
        "Sodium": sodium,
        "Hemoglobin": hemoglobin,
        "NT_proBNP": ntprobnp,
        "Ejection_Fraction": ef
    }

    if st.button("Predict Readmission Risk"):
        input_df = engineer_features(pd.DataFrame([patient]))
        probability = float(model.predict_proba(input_df)[0, 1])
        prediction = int(probability >= 0.50)

        if probability >= 0.70:
            st.error(f"High Risk: {probability:.1%} probability of 30-day readmission")
        elif probability >= 0.40:
            st.warning(f"Medium Risk: {probability:.1%} probability of 30-day readmission")
        else:
            st.success(f"Low Risk: {probability:.1%} probability of 30-day readmission")

        st.subheader("Why this patient may be readmitted")
        for reason in rule_based_reasons(patient):
            st.write(f"- {reason}")

        st.subheader("Recommended Clinical Actions")
        if probability >= 0.70:
            st.write("- Schedule follow-up within 7 days.")
            st.write("- Review medication adherence and discharge plan.")
            st.write("- Consider care management or home health referral.")
            st.write("- Monitor cardiac and renal indicators closely.")
        elif probability >= 0.40:
            st.write("- Schedule standard follow-up and provide discharge education.")
            st.write("- Review risk factors before discharge.")
        else:
            st.write("- Continue routine discharge planning and patient education.")

with tab2:
    st.subheader("Model Comparison")
    if not metrics.empty:
        st.dataframe(metrics, use_container_width=True)
        best = metrics.sort_values(["roc_auc", "recall", "f1"], ascending=False).iloc[0]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Best Model", best["model"])
        c2.metric("ROC-AUC", f"{best['roc_auc']:.3f}")
        c3.metric("Recall", f"{best['recall']:.3f}")
        c4.metric("F1 Score", f"{best['f1']:.3f}")
    else:
        st.info("Run src/train_model.py to generate performance reports.")

with tab3:
    st.subheader("Population Readmission Insights")
    if not data.empty:
        readmit_rate = data["Readmission_30Days"].mean()
        st.metric("Overall 30-Day Readmission Rate", f"{readmit_rate:.1%}")

        col_a, col_b = st.columns(2)
        with col_a:
            if "Age" in data.columns:
                data["Age_Group"] = pd.cut(data["Age"], bins=[0, 50, 65, 75, 100], labels=["<50", "50-64", "65-74", "75+"])
                st.bar_chart(data.groupby("Age_Group")["Readmission_30Days"].mean())

        with col_b:
            if "Discharge_Disposition" in data.columns:
                st.bar_chart(data.groupby("Discharge_Disposition")["Readmission_30Days"].mean())

        st.write("Sample engineered data")
        st.dataframe(data.head(20), use_container_width=True)
    else:
        st.info("Processed data not found. Run src/data_cleaning.py first.")
