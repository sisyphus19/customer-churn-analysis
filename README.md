## Customer Churn Analysis & Prediction

This project implements an end-to-end **Customer Churn Prediction and Business Insight System** using the Telco Customer Churn dataset. It focuses on **data analysis**, **interpretability**, and **business impact**, not just raw model accuracy.

### Project Overview

- **Goal**: Analyze customer behavior, predict churn probability, explain key churn drivers, and translate them into actionable business strategies.
- **Tech stack**: Python, Pandas, Scikit-learn, Matplotlib, Seaborn, SHAP, and optional Streamlit dashboard.

### Project Structure

- `data/raw/` – Original Telco dataset CSV.
- `data/processed/` – Cleaned and feature-enriched datasets.
- `notebooks/` – EDA, feature engineering, modeling, and business analysis.
- `src/` – Reusable Python modules for loading, preprocessing, modeling, evaluation, explainability, and segmentation.
- `models/` – Saved churn model (`churn_model.pkl`).
- `reports/figures/` – Plots and visualizations.
- `reports/insights.md` – Written business insights and recommendations.
- `app/streamlit_app.py` – Optional interactive dashboard.

### Dataset

Use the **Telco Customer Churn** dataset (e.g. from Kaggle). Place the CSV as:

- `data/raw/Telco-Customer-Churn.csv`

The `src/data_loader.py` module handles:

- Converting `TotalCharges` to numeric
- Dropping rows with missing values
- Normalizing categorical types

### Methodology

1. **Data Ingestion & Cleaning** (`src/data_loader.py`, `data/processed/`).
2. **Exploratory Data Analysis** (`notebooks/01_eda.ipynb`):
   - Target distribution
   - Churn vs tenure, contract type, and monthly charges
   - Histograms, boxplots, and correlation heatmaps.
3. **Feature Engineering** (`src/feature_engineering.py`, `notebooks/02_feature_engineering.ipynb`):
   - Tenure buckets
   - Monthly charge categories
   - Derived features like `avg_monthly_revenue`, `service_count`, `contract_length_flag`.
4. **Modeling** (`src/train_model.py`, `notebooks/03_modeling.ipynb`):
   - Logistic Regression, Random Forest, Gradient Boosting
   - Scikit-learn pipelines with `StandardScaler`
   - Metrics: Accuracy, Precision, Recall, F1, ROC-AUC
   - Persist best model to `models/churn_model.pkl`.
5. **Evaluation & Business Impact** (`src/evaluation.py`, `reports/figures/`):
   - Confusion matrix, ROC, Precision–Recall curves
   - Expected profit of retention campaigns using simple assumptions.
6. **Explainability** (`src/explainability.py`):
   - Feature importance (permutation-based)
   - SHAP value computation and summary plots
   - Identification of key churn drivers.
7. **Customer Segmentation** (`src/segmentation.py`, `notebooks/04_business_analysis.ipynb`):
   - Churn probability bands: Low / Moderate / High / Critical risk
   - Suggested strategies per segment.

### Streamlit Dashboard (Optional)

The dashboard in `app/streamlit_app.py` allows:

- Uploading a CSV of customers
- Predicting churn probability using the trained model
- Viewing risk segments (Low / Moderate / High / Critical)
- Inspecting risk distribution.

Run with:

```bash
streamlit run app/streamlit_app.py
```

### Getting Started

1. Create and activate a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Download the Telco Customer Churn dataset and place it under `data/raw/`.
4. Run the notebooks in order:
   - `notebooks/01_eda.ipynb`
   - `notebooks/02_feature_engineering.ipynb`
   - `notebooks/03_modeling.ipynb`
   - `notebooks/04_business_analysis.ipynb`

5. After training the model, run the Streamlit app if desired.

### Results & Business Insights

Final deliverables include:

- Trained and saved churn prediction model
- Churn probability predictions and risk segmentation
- Feature importance and SHAP-based explanations
- Business recommendations documented in `reports/insights.md`

You can enrich this project further with hyperparameter tuning, survival analysis, uplift modeling, and retention strategy simulations.

