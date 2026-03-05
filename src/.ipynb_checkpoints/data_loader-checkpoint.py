import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

import os
from typing import Optional

import numpy as np
import pandas as pd


def load_raw_telco_data(path: str) -> pd.DataFrame:
    """
    Load the Telco Customer Churn dataset from a CSV file.

    Parameters
    ----------
    path : str
        Path to the CSV file.

    Returns
    -------
    pd.DataFrame
        Raw dataframe as loaded from disk.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset not found at: {path}")

    df = pd.read_csv(path)
    return df


def clean_telco_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean and preprocess the Telco Customer Churn dataset.

    Operations:
    - Convert TotalCharges to numeric
    - Drop rows with missing values
    - Normalize categorical column types

    Parameters
    ----------
    df : pd.DataFrame
        Raw dataframe.

    Returns
    -------
    pd.DataFrame
        Cleaned dataframe.
    """
    df = df.copy()

    # Standard expected column names in Telco dataset; be defensive if missing
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
        df["TotalCharges"] = df["TotalCharges"].fillna(0)

    # Strip whitespace from string columns and unify dtypes
    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = df[col].astype(str).str.strip()

    # Drop rows with any missing values after conversion
    df = df.replace({"": np.nan})
    df = df.dropna(axis=0).reset_index(drop=True)

    return df


def load_data(path: str, save_clean_path: Optional[str] = None) -> pd.DataFrame:
    """
    Load and clean the Telco Customer Churn dataset.

    Parameters
    ----------
    path : str
        Path to the raw CSV file.
    save_clean_path : Optional[str], default=None
        If provided, save the cleaned dataframe to this location as CSV.

    Returns
    -------
    pd.DataFrame
        Cleaned dataframe.
    """
    df_raw = load_raw_telco_data(path)
    df_clean = clean_telco_data(df_raw)

    if save_clean_path is not None:
        os.makedirs(os.path.dirname(save_clean_path), exist_ok=True)
        df_clean.to_csv(save_clean_path, index=False)

    return df_clean


__all__ = ["load_raw_telco_data", "clean_telco_data", "load_data"]

