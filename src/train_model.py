import json
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier

from src.config import RAW_DATA_PATH, MODEL_PATH, METADATA_PATH, TARGET, DROP_TARGETS, PROJECT_ROOT
from src.data_cleaning import load_and_clean

def train():
    df = load_and_clean(RAW_DATA_PATH)

    model_df = df.drop(columns=["Patient_ID"] + DROP_TARGETS, errors="ignore")
    X = model_df.drop(columns=[TARGET])
    y = model_df[TARGET].astype(int)

    numeric_features = X.select_dtypes(include=["int64", "float64", "int32", "float32"]).columns.tolist()
    categorical_features = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", Pipeline(steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]), numeric_features),
            ("cat", Pipeline(steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore"))
            ]), categorical_features)
        ]
    )

    models = {
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=10, min_samples_split=5,
            class_weight="balanced", random_state=42, n_jobs=-1
        ),
        "Extra Trees": ExtraTreesClassifier(
            n_estimators=300, max_depth=10, min_samples_split=5,
            class_weight="balanced", random_state=42, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42)
    }

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    results = []
    trained = {}

    for name, clf in models.items():
        pipe = Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("selector", SelectKBest(score_func=mutual_info_classif, k="all")),
            ("model", clf)
        ])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        proba = pipe.predict_proba(X_test)[:, 1]

        results.append({
            "model": name,
            "accuracy": accuracy_score(y_test, pred),
            "precision": precision_score(y_test, pred, zero_division=0),
            "recall": recall_score(y_test, pred, zero_division=0),
            "f1": f1_score(y_test, pred, zero_division=0),
            "roc_auc": roc_auc_score(y_test, proba)
        })
        trained[name] = pipe

    results_df = pd.DataFrame(results).sort_values(["roc_auc", "recall", "f1"], ascending=False)
    best_name = results_df.iloc[0]["model"]
    best_model = trained[best_name]

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, MODEL_PATH)

    reports_dir = PROJECT_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(reports_dir / "model_comparison.csv", index=False)

    best_pred = best_model.predict(X_test)
    report = classification_report(y_test, best_pred, output_dict=True, zero_division=0)
    (reports_dir / "classification_report.json").write_text(json.dumps(report, indent=2))
    (reports_dir / "confusion_matrix.json").write_text(json.dumps(confusion_matrix(y_test, best_pred).tolist(), indent=2))

    metadata = {
        "target": TARGET,
        "best_model": best_name,
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "training_rows": int(len(df)),
        "test_size": 0.2,
        "class_balance": {str(k): int(v) for k, v in y.value_counts().to_dict().items()}
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2))

    print("Best model:", best_name)
    print(results_df)

if __name__ == "__main__":
    train()
