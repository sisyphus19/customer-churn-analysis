import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.calibration import CalibratedClassifierCV

from src.data_loader import load_data
from src.feature_engineering import build_feature_dataset


DATA_PATH = PROJECT_ROOT / "data/raw/Telco-Customer-Churn.csv"
MODEL_PATH = PROJECT_ROOT / "models/churn_model.pkl"


def train_model():

    print("Loading data...")
    df = load_data(DATA_PATH)

    # Build feature dataset
    print("Building features...")
    X, y, _, df_features = build_feature_dataset(df)
    df_features = df_features.drop(columns=["customerID", "Churn"], errors="ignore")

    # Drop identifier columns if present
    df_features = df_features.drop(columns=["customerID"], errors="ignore")

    # Identify column types
    numeric_features = df_features.select_dtypes(include=["int64", "float64"]).columns
    categorical_features = [
        c for c in df_features.select_dtypes(include=["object", "category"]).columns
        if c != "Churn"
    ]

    print("Numeric features:", list(numeric_features))
    print("Categorical features:", list(categorical_features))

    # Preprocessing
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ]
    )

    # Full pipeline
    base_model = GradientBoostingClassifier(random_state=42)

    calibrated_model = CalibratedClassifierCV(
        base_model,
        method="sigmoid",
        cv=5
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", calibrated_model),
        ]
    )

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        df_features, y, test_size=0.2, random_state=42, stratify=y
    )

    print("Training model...")
    model.fit(X_train, y_train)

    # Evaluate
    print("Evaluating model...")
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    print("ROC-AUC:", roc_auc_score(y_test, y_proba))

    # Save pipeline
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    print(f"\nModel saved to: {MODEL_PATH}")


if __name__ == "__main__":
    train_model()