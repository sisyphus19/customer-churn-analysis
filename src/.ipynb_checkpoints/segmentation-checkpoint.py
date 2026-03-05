import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from dataclasses import dataclass
from typing import List

import numpy as np
import pandas as pd


@dataclass
class RiskBand:
    lower: float
    upper: float
    label: str


DEFAULT_RISK_BANDS: List[RiskBand] = [
    RiskBand(0.0, 0.2, "Low Risk"),
    RiskBand(0.2, 0.5, "Moderate Risk"),
    RiskBand(0.5, 0.8, "High Risk"),
    RiskBand(0.8, 1.01, "Critical Risk"),
]


def assign_risk_segment(proba: float, bands: List[RiskBand] = DEFAULT_RISK_BANDS) -> str:
    for band in bands:
        if band.lower <= proba < band.upper:
            return band.label
    return "Unknown"


def build_risk_dataframe(
    customer_ids: np.ndarray,
    churn_probabilities: np.ndarray,
    bands: List[RiskBand] = DEFAULT_RISK_BANDS,
) -> pd.DataFrame:
    df = pd.DataFrame(
        {
            "customer_id": customer_ids,
            "churn_probability": churn_probabilities,
        }
    )
    df["risk_segment"] = df["churn_probability"].apply(lambda p: assign_risk_segment(p, bands))
    return df


__all__ = [
    "RiskBand",
    "DEFAULT_RISK_BANDS",
    "assign_risk_segment",
    "build_risk_dataframe",
]

