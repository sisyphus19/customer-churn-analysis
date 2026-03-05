import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from dataclasses import dataclass
from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    confusion_matrix,
)


@dataclass
class BusinessAssumptions:
    retention_campaign_cost: float = 10.0
    average_customer_value: float = 200.0


def plot_confusion_matrix(
    y_true: np.ndarray, y_pred: np.ndarray, save_path: str | None = None
) -> None:
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(cmap="Blues")
    plt.title("Confusion Matrix")
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, bbox_inches="tight")
    plt.close()


def plot_roc_curve(
    y_true: np.ndarray, y_prob: np.ndarray, save_path: str | None = None
) -> None:
    RocCurveDisplay.from_predictions(y_true, y_prob)
    plt.title("ROC Curve")
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, bbox_inches="tight")
    plt.close()


def plot_precision_recall_curve(
    y_true: np.ndarray, y_prob: np.ndarray, save_path: str | None = None
) -> None:
    PrecisionRecallDisplay.from_predictions(y_true, y_prob)
    plt.title("Precision–Recall Curve")
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, bbox_inches="tight")
    plt.close()


def expected_profit(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    assumptions: BusinessAssumptions | None = None,
) -> Dict[str, float]:
    """
    Compute business profit of targeting predicted high-risk customers.
    """
    if assumptions is None:
        assumptions = BusinessAssumptions()

    y_pred = (y_prob >= threshold).astype(int)
    tp = np.sum((y_true == 1) & (y_pred == 1))
    fp = np.sum((y_true == 0) & (y_pred == 1))

    revenue_from_retained = tp * assumptions.average_customer_value
    campaign_cost = (tp + fp) * assumptions.retention_campaign_cost
    profit = revenue_from_retained - campaign_cost

    return {
        "threshold": threshold,
        "tp": float(tp),
        "fp": float(fp),
        "revenue_from_retained": float(revenue_from_retained),
        "campaign_cost": float(campaign_cost),
        "profit": float(profit),
    }


__all__ = [
    "BusinessAssumptions",
    "plot_confusion_matrix",
    "plot_roc_curve",
    "plot_precision_recall_curve",
    "expected_profit",
]

