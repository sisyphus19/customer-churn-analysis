import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder


TENURE_BUCKETS: List[Tuple[int, int]] = [
    (0, 12),
    (12, 24),
    (24, 48),
    (48, 1000),
]


def add_tenure_bucket(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "tenure" not in df.columns:
        return df

    def _bucket(tenure: float) -> str:
        for lower, upper in TENURE_BUCKETS:
            if lower <= tenure < upper:
                if upper == 1000:
                    return f"{lower}+"
                return f"{lower}-{upper}"
        return "unknown"

    df["tenure_bucket"] = df["tenure"].astype(float).apply(_bucket)
    return df


def add_monthly_charge_category(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "MonthlyCharges" not in df.columns:
        return df

    q1 = df["MonthlyCharges"].quantile(0.33)
    q2 = df["MonthlyCharges"].quantile(0.66)

    def _cat(x: float) -> str:
        if x <= q1:
            return "Low"
        if x <= q2:
            return "Medium"
        return "High"

    df["MonthlyChargesCategory"] = df["MonthlyCharges"].astype(float).apply(_cat)
    return df


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    if {"TotalCharges", "tenure"}.issubset(df.columns):
        df["avg_monthly_revenue"] = np.where(
            df["tenure"] > 0,
            df["TotalCharges"] / df["tenure"],
            df["MonthlyCharges"] if "MonthlyCharges" in df.columns else df["TotalCharges"],
        )

    service_cols = [
        c
        for c in df.columns
        if c
        not in {
            "customerID",
            "tenure",
            "Churn",
            "MonthlyCharges",
            "TotalCharges",
            "gender",
            "SeniorCitizen",
            "Partner",
            "Dependents",
        }
        and df[c].dtype == "object"
    ]
    if service_cols:
        df["service_count"] = df[service_cols].apply(
            lambda row: sum(val in ("Yes", "Fiber optic") for val in row), axis=1
        )

    if "Contract" in df.columns:
        df["contract_length_flag"] = df["Contract"].apply(
            lambda x: "LongTerm" if x in ("One year", "Two year") else "ShortTerm"
        )

    return df


def encode_categoricals(
    df: pd.DataFrame, target_col: str = "Churn"
) -> Tuple[pd.DataFrame, np.ndarray, OneHotEncoder]:
    """
    One-hot encode categorical variables and return design matrix X, target y,
    and fitted encoder.
    """
    df = df.copy()
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not in dataframe.")

    y = df[target_col].map({"Yes": 1, "No": 0}).values
    X_raw = df.drop(columns=[target_col, "customerID"], errors="ignore")

    cat_cols = X_raw.select_dtypes(include=["object"]).columns.tolist()
    num_cols = X_raw.select_dtypes(exclude=["object"]).columns.tolist()

    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    X_cat = encoder.fit_transform(X_raw[cat_cols]) if cat_cols else np.empty((len(df), 0))
    X_num = X_raw[num_cols].to_numpy(dtype=float) if num_cols else np.empty((len(df), 0))

    X = np.hstack([X_num, X_cat])
    return pd.DataFrame(X), y, encoder


def build_feature_dataset(df: pd.DataFrame, target_col: str = "Churn"):
    df_fe = add_tenure_bucket(df)
    df_fe = add_monthly_charge_category(df_fe)
    df_fe = add_derived_features(df_fe)
    X, y, encoder = encode_categoricals(df_fe, target_col=target_col)
    return X, y, encoder, df_fe


__all__ = [
    "add_tenure_bucket",
    "add_monthly_charge_category",
    "add_derived_features",
    "encode_categoricals",
    "build_feature_dataset",
]

