import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from typing import Dict

import numpy as np
import shap
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)
from sklearn.pipeline import Pipeline


# =========================
# Profit-based evaluation
# =========================

def compute_profit(
    y_true,
    y_pred,
    customer_value: int = 200,
    intervention_cost: int = 10,
) -> int:
    """
    Estimate business profit from retention campaigns.

    Business rule:
    If predicted churn = 1 we target the customer.

    - If they actually churn → save customer_value
    - If they would not churn → lose intervention_cost
    """

    profit = 0

    for actual, predicted in zip(y_true, y_pred):

        if predicted == 1:

            if actual == 1:
                profit += customer_value
            else:
                profit -= intervention_cost

    return profit


# =========================
# Standard ML metrics
# =========================

def evaluate_model(
    y_true,
    y_pred,
    y_proba=None,
) -> Dict[str, float]:

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1_score": f1_score(y_true, y_pred),
    }

    if y_proba is not None:
        metrics["roc_auc"] = roc_auc_score(y_true, y_proba)

    return metrics


# =========================
# Combined business + ML metrics
# =========================

def evaluate_business_metrics(
    y_true,
    y_pred,
    y_proba=None,
    customer_value: int = 200,
    intervention_cost: int = 10,
) -> Dict[str, float]:

    metrics = evaluate_model(y_true, y_pred, y_proba)

    profit = compute_profit(
        y_true,
        y_pred,
        customer_value=customer_value,
        intervention_cost=intervention_cost,
    )

    metrics["estimated_profit"] = profit

    return metrics


# =========================
# SHAP Explainability
# =========================

def compute_shap_values(model, X_sample):
    """
    Compute SHAP values for tree-based models inside sklearn pipelines.
    """

    # Extract pipeline components
    if isinstance(model, Pipeline):

        preprocessor = model.named_steps["preprocessor"]
        classifier = model.named_steps["classifier"]

        # Handle calibrated models
        if hasattr(classifier, "base_estimator"):
            classifier = classifier.base_estimator

        X_transformed = preprocessor.transform(X_sample)

    else:
        classifier = model
        X_transformed = X_sample

    explainer = shap.TreeExplainer(classifier)

    shap_values = explainer.shap_values(X_transformed)

    return shap_values, X_transformed


def plot_shap_summary(model, X_sample, save_path: str | None = None):
    """
    Generate SHAP summary plot for feature importance.
    """

    shap_values, X_transformed = compute_shap_values(model, X_sample)

    plt.figure()

    shap.summary_plot(
        shap_values,
        X_transformed,
        show=False
    )

    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path)

    plt.close()


# =========================
# Print evaluation report
# =========================

def print_evaluation_report(
    y_true,
    y_pred,
    y_proba=None,
):

    metrics = evaluate_business_metrics(y_true, y_pred, y_proba)

    print("\nModel Evaluation Report")
    print("-" * 40)

    for k, v in metrics.items():
        print(f"{k}: {v}")

    print("-" * 40)


__all__ = [
    "compute_profit",
    "evaluate_model",
    "evaluate_business_metrics",
    "compute_shap_values",
    "plot_shap_summary",
    "print_evaluation_report",
]