import pandas as pd
from src.config import RAW_DATA_PATH, PROCESSED_DATA_PATH
from src.feature_engineering import engineer_features

def load_and_clean(path=RAW_DATA_PATH):
    df = pd.read_csv(path)
    df = df.drop(columns=[c for c in df.columns if c.strip() == "]"], errors="ignore")
    df = df.dropna(axis=1, how="all")
    df = df.drop_duplicates()
    df = engineer_features(df)
    return df

if __name__ == "__main__":
    cleaned = load_and_clean()
    PROCESSED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(PROCESSED_DATA_PATH, index=False)
    print(f"Saved cleaned data to {PROCESSED_DATA_PATH}")
