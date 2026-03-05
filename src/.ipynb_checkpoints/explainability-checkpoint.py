import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from typing import List

import joblib
import matplotlib.pyplot as plt
import numpy as np
import shap

from sklearn.pipeline import Pipeline
from sklearn.inspection import permutation_importance


# ----------------------------------------------------
# Permutation Feature Importance
# ----------------------------------------------------

def compute_feature_importance(
    model: Pipeline,
    X,
    y,
    feature_names: List[str],
    save_path: str | None = None,
) -> np.ndarray:
    """
    Compute permutation feature importance for a trained pipeline.
    """

    result = permutation_importance(
        model,
        X,
        y,
        n_repeats=10,
        random_state=42,
        n_jobs=-1,
    )

    importances = result.importances_mean

    sorted_idx = np.argsort(importances)[::-1]
    sorted_importances = importances[sorted_idx]
    sorted_names = [feature_names[i] for i in sorted_idx]

    plt.figure(figsize=(8, 6))

    plt.barh(sorted_names[:20][::-1], sorted_importances[:20][::-1])

    plt.xlabel("Importance")
    plt.title("Top Feature Importances (Permutation)")
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, bbox_inches="tight")

    plt.close()

    return importances


# ----------------------------------------------------
# SHAP Explainability
# ----------------------------------------------------

def compute_shap_values(model: Pipeline, X):
    """
    Compute SHAP values for a pipeline model.
    """

    if isinstance(model, Pipeline):

        preprocessor = model.named_steps["preprocessor"]
        classifier = model.named_steps["classifier"]

        # Handle calibrated models
        if hasattr(classifier, "calibrated_classifiers_"):
            classifier = classifier.calibrated_classifiers_[0].estimator

        X_transformed = preprocessor.transform(X)

    else:
        classifier = model
        X_transformed = X

    explainer = shap.TreeExplainer(classifier)

    shap_values = explainer.shap_values(X_transformed)

    return shap_values, X_transformed


# ----------------------------------------------------
# Model Loader
# ----------------------------------------------------

def load_trained_model(model_path: str = "models/churn_model.pkl") -> Pipeline:

    return joblib.load(model_path)


__all__ = [
    "compute_feature_importance",
    "compute_shap_values",
    "load_trained_model",
]