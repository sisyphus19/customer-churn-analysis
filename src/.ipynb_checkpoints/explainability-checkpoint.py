import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from pathlib import Path
from typing import List, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline


def compute_feature_importance(
    model: Pipeline,
    feature_names: List[str],
    X: np.ndarray,
    save_path: str | None = None,
) -> np.ndarray:
    """
    Compute permutation feature importance for any fitted pipeline.
    """
    estimator = model
    if isinstance(model, Pipeline):
        estimator = model[-1]

    result = permutation_importance(
        model, X, model.predict(X), n_repeats=10, random_state=42, n_jobs=-1
    )
    importances = result.importances_mean

    sorted_idx = np.argsort(importances)[::-1]
    sorted_importances = importances[sorted_idx]
    sorted_names = [feature_names[i] for i in sorted_idx]

    plt.figure(figsize=(8, 6))
    plt.barh(sorted_names[:20][::-1], sorted_importances[:20][::-1])
    plt.xlabel("Importance")
    plt.title("Top Feature Importances (permutation)")
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, bbox_inches="tight")
    plt.close()

    return importances


def compute_shap_values(
    model: Pipeline,
    X: np.ndarray,
    feature_names: List[str],
    summary_plot_path: str | None = None,
) -> Tuple[np.ndarray, shap._explanation.Explanation]:
    """
    Compute SHAP values and optionally save a summary plot.
    """
    estimator = model
    if isinstance(model, Pipeline):
        estimator = model[-1]

    if isinstance(estimator, RandomForestClassifier):
        explainer = shap.TreeExplainer(estimator)
    else:
        explainer = shap.Explainer(model, X)

    shap_values = explainer(X)

    if summary_plot_path is not None:
        Path(summary_plot_path).parent.mkdir(parents=True, exist_ok=True)
        plt.figure()
        shap.summary_plot(shap_values, X, feature_names=feature_names, show=False)
        plt.tight_layout()
        plt.savefig(summary_plot_path, bbox_inches="tight")
        plt.close()

    return shap_values.values, shap_values


def load_trained_model(model_path: str = "models/churn_model.pkl") -> Pipeline:
    return joblib.load(model_path)


__all__ = [
    "compute_feature_importance",
    "compute_shap_values",
    "load_trained_model",
]

