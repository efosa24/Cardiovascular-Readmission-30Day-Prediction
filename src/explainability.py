import pandas as pd

def rule_based_reasons(row: dict):
    """Clinical reason engine used in the dashboard."""
    reasons = []

    def add(condition, reason):
        if condition:
            reasons.append(reason)

    add(row.get("Age", 0) >= 70, "Advanced age increases vulnerability after discharge.")
    add(row.get("Length_of_Stay", 0) >= 7, "Long hospital stay may indicate higher illness severity.")
    add(row.get("Previous_Admissions", 0) > 0, "Prior admissions are a strong readmission risk signal.")
    add(row.get("Heart_Rate", 0) > 100 or row.get("Heart_Rate", 0) < 60, "Abnormal heart rate suggests clinical instability.")
    add(row.get("Systolic_BP", 120) < 90 or row.get("Systolic_BP", 120) > 160, "Abnormal blood pressure may increase post-discharge risk.")
    add(row.get("Respiratory_Rate", 16) > 22, "High respiratory rate may indicate cardiopulmonary stress.")
    add(row.get("BUN", 0) > 20, "High BUN may indicate renal stress or dehydration risk.")
    add(row.get("Creatinine", 0) > 1.3, "Elevated creatinine may indicate kidney dysfunction.")
    add(row.get("Sodium", 140) < 135 or row.get("Sodium", 140) > 145, "Abnormal sodium may reflect fluid or electrolyte imbalance.")
    add(row.get("Hemoglobin", 15) < 12, "Low hemoglobin may worsen cardiovascular outcomes.")
    add(row.get("NT_proBNP", 0) > 900, "High NT-proBNP is associated with heart failure severity.")
    add(row.get("Ejection_Fraction", 60) < 40, "Low ejection fraction indicates reduced cardiac pumping function.")

    if not reasons:
        reasons.append("No major clinical risk triggers were detected from the entered values.")

    return reasons
