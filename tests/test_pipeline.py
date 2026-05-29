import pandas as pd
from src.feature_engineering import engineer_features

def test_engineer_features_creates_risk_score():
    df = pd.DataFrame([{
        "Age": 75,
        "Length_of_Stay": 8,
        "Previous_Admissions": 2,
        "Heart_Rate": 105,
        "Systolic_BP": 170,
        "Diastolic_BP": 90,
        "Respiratory_Rate": 24,
        "BUN": 30,
        "Creatinine": 1.5,
        "Sodium": 132,
        "Hemoglobin": 11,
        "NT_proBNP": 1200,
        "Ejection_Fraction": 35
    }])
    out = engineer_features(df)
    assert "Clinical_Risk_Score" in out.columns
    assert out.loc[0, "Clinical_Risk_Score"] > 0
