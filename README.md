# CardioReadmit AI: Cardiovascular Hospital Readmission Prediction

This is a production-ready machine learning project that predicts whether a cardiovascular patient is likely to be readmitted within 30 days after discharge.

## Business Problem

Hospital readmissions create high costs, reduce patient quality of life, and may expose hospitals to quality penalties. Cardiovascular patients are especially vulnerable because readmission risk can be driven by age, prior admissions, abnormal vital signs, heart failure severity, renal indicators, anemia, and discharge disposition.

This project helps clinical and operational teams:

- Predict 30-day readmission risk.
- Identify why a patient may be readmitted.
- Prioritize high-risk patients for follow-up.
- Support discharge planning and care management.

## Dataset

The project uses the uploaded dataset:

`data/raw/Cardio Data.csv`

Target variable:

`Readmission_30Days`

## Project Structure

```text
cardiovascular-readmission-prediction-production/
├── data/
│   ├── raw/
│   └── processed/
├── src/
│   ├── config.py
│   ├── data_cleaning.py
│   ├── feature_engineering.py
│   ├── train_model.py
│   ├── predict.py
│   └── explainability.py
├── dashboard/
│   └── app.py
├── models/
│   ├── best_model.joblib
│   └── model_metadata.json
├── reports/
│   ├── model_comparison.csv
│   ├── classification_report.json
│   └── confusion_matrix.json
├── tests/
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

## Current Best Model

Best selected model from the training run:

**Extra Trees**

Model comparison is saved in:

`reports/model_comparison.csv`

## Features Created

The feature engineering pipeline creates clinically meaningful risk variables:

- Age risk indicators
- Long length-of-stay risk
- Prior admission risk
- Vital instability
- High BUN risk
- High creatinine risk
- Abnormal sodium risk
- Low hemoglobin risk
- High NT-proBNP risk
- Low ejection fraction risk
- Clinical risk score
- Admission-stay interaction
- Cardiac function risk index

## Run Locally

```bash
pip install -r requirements.txt
python -m src.train_model
streamlit run dashboard/app.py
```

## Run with Docker

```bash
docker compose up --build
```

Then open:

`http://localhost:8504`

## Dashboard Pages

The Streamlit dashboard includes:

1. **Patient Prediction**
   - Enter patient characteristics.
   - Predict 30-day readmission probability.
   - Display low, medium, or high risk.
   - Explain why the patient may be readmitted.

2. **Model Performance**
   - Show accuracy, precision, recall, F1, and ROC-AUC.
   - Compare multiple models.

3. **Population Insights**
   - Overall readmission rate.
   - Readmission by age group.
   - Readmission by discharge disposition.
   - View engineered data.

## Why the Patient May Be Readmitted

The dashboard includes a clinical explanation engine. It flags risk factors such as:

- Advanced age
- Long hospital stay
- Prior admissions
- Abnormal heart rate
- Abnormal blood pressure
- High respiratory rate
- High BUN
- Elevated creatinine
- Abnormal sodium
- Low hemoglobin
- High NT-proBNP
- Low ejection fraction

## Important Note About 90%+ Performance

Achieving 90%+ accuracy in hospital readmission prediction is difficult with small or synthetic datasets. In healthcare ML, ROC-AUC, recall, and calibration are often more meaningful than accuracy. To improve performance, add more longitudinal data such as medication history, lab trends, diagnosis codes, emergency visits, and prior hospitalization patterns.
