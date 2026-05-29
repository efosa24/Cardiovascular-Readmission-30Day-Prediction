import numpy as np
import pandas as pd

def engineer_features(data: pd.DataFrame) -> pd.DataFrame:
    """Create clinically meaningful cardiovascular readmission features."""
    data = data.copy()

    numeric_cols = [
        "Age", "Length_of_Stay", "Previous_Admissions", "Pulse", "Temperature",
        "Heart_Rate", "Systolic_BP", "Diastolic_BP", "Respiratory_Rate",
        "BUN", "Creatinine", "Sodium", "Hemoglobin", "NT_proBNP", "Ejection_Fraction"
    ]

    for col in numeric_cols:
        if col in data.columns:
            data[col] = pd.to_numeric(data[col], errors="coerce")

    if "Age" in data.columns:
        data["Age_Risk_70Plus"] = (data["Age"] >= 70).astype(int)
        data["Age_Risk_80Plus"] = (data["Age"] >= 80).astype(int)

    if "Length_of_Stay" in data.columns:
        data["Long_Stay_Risk"] = (data["Length_of_Stay"] >= 7).astype(int)

    if "Previous_Admissions" in data.columns:
        data["Prior_Admission_Flag"] = (data["Previous_Admissions"] > 0).astype(int)
        data["High_Prior_Admission_Risk"] = (data["Previous_Admissions"] >= 2).astype(int)

    if {"Heart_Rate", "Systolic_BP", "Diastolic_BP", "Respiratory_Rate"}.issubset(data.columns):
        data["Vital_Instability"] = (
            (data["Heart_Rate"] > 100) |
            (data["Heart_Rate"] < 60) |
            (data["Systolic_BP"] < 90) |
            (data["Systolic_BP"] > 160) |
            (data["Diastolic_BP"] > 100) |
            (data["Respiratory_Rate"] > 22)
        ).astype(int)

    if "BUN" in data.columns:
        data["High_BUN_Risk"] = (data["BUN"] > 20).astype(int)

    if "Creatinine" in data.columns:
        data["High_Creatinine_Risk"] = (data["Creatinine"] > 1.3).astype(int)

    if "Sodium" in data.columns:
        data["Abnormal_Sodium_Risk"] = ((data["Sodium"] < 135) | (data["Sodium"] > 145)).astype(int)

    if "Hemoglobin" in data.columns:
        data["Low_Hemoglobin_Risk"] = (data["Hemoglobin"] < 12).astype(int)

    if "NT_proBNP" in data.columns:
        data["High_NTproBNP_Risk"] = (data["NT_proBNP"] > 900).astype(int)

    if "Ejection_Fraction" in data.columns:
        data["Low_Ejection_Fraction_Risk"] = (data["Ejection_Fraction"] < 40).astype(int)

    risk_cols = [
        "Age_Risk_70Plus", "Long_Stay_Risk", "Prior_Admission_Flag",
        "High_Prior_Admission_Risk", "Vital_Instability", "High_BUN_Risk",
        "High_Creatinine_Risk", "Abnormal_Sodium_Risk", "Low_Hemoglobin_Risk",
        "High_NTproBNP_Risk", "Low_Ejection_Fraction_Risk"
    ]
    existing_risk_cols = [c for c in risk_cols if c in data.columns]
    data["Clinical_Risk_Score"] = data[existing_risk_cols].sum(axis=1)

    if {"Previous_Admissions", "Length_of_Stay"}.issubset(data.columns):
        data["Admission_Stay_Interaction"] = data["Previous_Admissions"] * data["Length_of_Stay"]

    if {"NT_proBNP", "Ejection_Fraction"}.issubset(data.columns):
        data["Cardiac_Function_Risk_Index"] = data["NT_proBNP"] / data["Ejection_Fraction"].replace(0, np.nan)
        data["Cardiac_Function_Risk_Index"] = data["Cardiac_Function_Risk_Index"].replace([np.inf, -np.inf], np.nan)

    return data
