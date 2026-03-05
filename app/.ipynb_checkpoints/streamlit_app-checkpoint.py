import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

import joblib
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import shap

from src.feature_engineering import build_feature_dataset
from src.segmentation import assign_risk_segment, RISK_STRATEGY
from src.explainability import compute_shap_values


@st.cache_resource
def load_model(path: str = "models/churn_model.pkl"):
    try:
        return joblib.load(path)
    except FileNotFoundError:
        st.error("Trained model not found. Please train and save the model first.")
        return None


st.set_page_config(page_title="Customer Churn Prediction", layout="wide")

st.title("Customer Churn Prediction Dashboard")

st.write(
    "Upload Telco customer data to predict churn probability, view risk segments, "
    "and explore key drivers."
)

model = load_model()

uploaded_file = st.file_uploader("Upload customer CSV", type=["csv"])


if uploaded_file is not None and model is not None:

    from src.data_loader import clean_telco_data

    raw_df = pd.read_csv(uploaded_file)
    raw_df = clean_telco_data(raw_df)

    # Feature engineering
    _, _, _, df_features = build_feature_dataset(raw_df)

    df_features = df_features.drop(columns=["customerID"], errors="ignore")

    # Model prediction
    proba = model.predict_proba(df_features)[:, 1]

    raw_df["churn_probability"] = proba
    raw_df["risk_segment"] = raw_df["churn_probability"].apply(assign_risk_segment)
    raw_df["recommended_strategy"] = raw_df["risk_segment"].map(RISK_STRATEGY)

    # Probability summary
    st.write("Probability summary")
    st.write(raw_df["churn_probability"].describe())

    # Predictions table
    st.subheader("Predictions")

    st.dataframe(
        raw_df[
            ["customerID", "churn_probability", "risk_segment", "recommended_strategy"]
        ]
    )

    # Top risk customers
    st.subheader("Top Customers at Risk")

    top_risk = raw_df.sort_values("churn_probability", ascending=False).head(10)

    st.dataframe(
        top_risk[
            ["customerID", "churn_probability", "risk_segment", "recommended_strategy"]
        ]
    )

    # Risk distribution
    st.subheader("Risk Distribution")

    st.bar_chart(raw_df["risk_segment"].value_counts())

    # ------------------------------------------------
    # SHAP Explanation
    # ------------------------------------------------

    st.subheader("Model Explanation (SHAP Feature Importance)")

    try:

        sample_size = min(100, len(df_features))
        sample = df_features.sample(sample_size)

        shap_values, X_transformed = compute_shap_values(model, sample)

        fig, ax = plt.subplots()

        shap.summary_plot(
            shap_values,
            X_transformed,
            show=False
        )

        st.pyplot(fig)

    except Exception as e:

        st.warning(f"SHAP explanation could not be generated: {e}")

else:
    st.info("Upload a CSV file to get started.")