import json
import joblib
import pandas as pd
from src.config import MODEL_PATH, METADATA_PATH, DROP_TARGETS, TARGET
from src.feature_engineering import engineer_features

def load_model():
    return joblib.load(MODEL_PATH)

def predict_readmission(patient_record: dict):
    model = load_model()
    df = pd.DataFrame([patient_record])
    df = engineer_features(df)
    df = df.drop(columns=["Patient_ID"] + DROP_TARGETS + [TARGET], errors="ignore")

    probability = float(model.predict_proba(df)[0, 1])
    prediction = int(probability >= 0.50)

    if probability >= 0.70:
        risk_level = "High"
    elif probability >= 0.40:
        risk_level = "Medium"
    else:
        risk_level = "Low"

    return {
        "prediction": prediction,
        "readmission_probability": probability,
        "risk_level": risk_level
    }
