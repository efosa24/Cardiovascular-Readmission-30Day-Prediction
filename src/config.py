from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "Cardio Data.csv"
PROCESSED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "cardio_cleaned_engineered.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "best_model.joblib"
METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"
TARGET = "Readmission_30Days"
DROP_TARGETS = ["Readmission_60Days", "Readmission_30or60Days"]
