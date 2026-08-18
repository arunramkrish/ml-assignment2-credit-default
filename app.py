"""
Streamlit app: Credit Card Default Prediction — Model Comparison Dashboard

Upload the test_data.csv (or any CSV with the same 23 feature columns, optionally
including the true label column 'default payment next month'), pick a model, and
see predictions, evaluation metrics, a confusion matrix, and a classification report.
"""

import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

st.set_page_config(
    page_title="Credit Card Default — Model Comparison",
    page_icon="💳",
    layout="wide",
)

TARGET_COL = "default payment next month"

MODEL_FILES = {
    "Logistic Regression": "model/logistic_regression.joblib",
    "Decision Tree": "model/decision_tree.joblib",
    "kNN": "model/knn.joblib",
    "Naive Bayes": "model/naive_bayes.joblib",
    "Random Forest (Ensemble)": "model/random_forest.joblib",
}


@st.cache_resource
def load_artifacts():
    models = {name: joblib.load(path) for name, path in MODEL_FILES.items()}
    scaler = joblib.load("model/scaler.joblib")
    with open("model/feature_names.json") as f:
        feature_names = json.load(f)
    with open("model/scaled_models.json") as f:
        scaled_flags = json.load(f)
    return models, scaler, feature_names, scaled_flags


@st.cache_data
def load_comparison_table():
    return pd.read_csv("model/metrics_comparison.csv")


models, scaler, feature_names, scaled_flags = load_artifacts()
comparison_df = load_comparison_table()

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
st.sidebar.title("💳 Controls")
st.sidebar.markdown(
    "Upload a CSV of test data (same columns as `test_data.csv`). "
    "Only test/sample data is expected here — not the full training set."
)

uploaded_file = st.sidebar.file_uploader("Upload test data (CSV)", type=["csv"])

model_choice = st.sidebar.selectbox(
    "Select a model",
    options=["All Models (compare)"] + list(models.keys()),
    index=0,
)

st.sidebar.markdown("---")
st.sidebar.caption(
    "Dataset: UCI 'Default of Credit Card Clients' — 30,000 instances, "
    "23 features, binary classification (default next month: yes/no)."
)

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
st.title("💳 Credit Card Default — Classification Model Comparison")
st.markdown(
    "This app demonstrates 5 classification models — **Logistic Regression, "
    "Decision Tree, kNN, Naive Bayes, and Random Forest (Ensemble)** — trained on "
    "the UCI *Default of Credit Card Clients* dataset."
)

st.subheader("📊 Training-time metrics (all 5 models)")
st.dataframe(
    comparison_df.style.format(
        {c: "{:.4f}" for c in comparison_df.columns if c != "ML Model Name"}
    ),
    use_container_width=True,
)

st.markdown("---")

if uploaded_file is None:
    st.info("⬅️ Upload a test CSV from the sidebar to run predictions and see live metrics.")
    st.stop()

# ---------------------------------------------------------------------------
# Load & validate uploaded data
# ---------------------------------------------------------------------------
data = pd.read_csv(uploaded_file)

missing_cols = [c for c in feature_names if c not in data.columns]
if missing_cols:
    st.error(
        f"Uploaded CSV is missing required feature columns: {missing_cols}. "
        f"Expected columns: {feature_names}"
    )
    st.stop()

has_labels = TARGET_COL in data.columns
X_raw = data[feature_names]
X_scaled = scaler.transform(X_raw)

st.success(f"Loaded {data.shape[0]} rows from `{uploaded_file.name}`.")

if has_labels:
    y_true = data[TARGET_COL].astype(int)
else:
    st.warning(
        f"No `{TARGET_COL}` column found — predictions will be shown, "
        "but evaluation metrics/confusion matrix require the true label column."
    )


def predict(model_name):
    model = models[model_name]
    X = X_scaled if scaled_flags[model_name] else X_raw.values
    preds = model.predict(X)
    proba = model.predict_proba(X)[:, 1]
    return preds, proba


def show_single_model(model_name):
    preds, proba = predict(model_name)

    result_df = data.copy()
    result_df["Predicted"] = preds
    result_df["Probability(default=1)"] = proba.round(4)

    st.subheader(f"🔎 Predictions — {model_name}")
    st.dataframe(result_df.head(50), use_container_width=True)
    st.caption(f"Showing first 50 of {len(result_df)} predictions.")

    if not has_labels:
        return

    st.subheader("📈 Evaluation metrics on uploaded data")
    m_col1, m_col2, m_col3, m_col4, m_col5, m_col6 = st.columns(6)
    acc = accuracy_score(y_true, preds)
    auc = roc_auc_score(y_true, proba)
    prec = precision_score(y_true, preds)
    rec = recall_score(y_true, preds)
    f1 = f1_score(y_true, preds)
    mcc = matthews_corrcoef(y_true, preds)

    m_col1.metric("Accuracy", f"{acc:.4f}")
    m_col2.metric("AUC", f"{auc:.4f}")
    m_col3.metric("Precision", f"{prec:.4f}")
    m_col4.metric("Recall", f"{rec:.4f}")
    m_col5.metric("F1 Score", f"{f1:.4f}")
    m_col6.metric("MCC", f"{mcc:.4f}")

    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown("**Confusion Matrix**")
        cm = confusion_matrix(y_true, preds)
        fig, ax = plt.subplots(figsize=(4, 3.5))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                    xticklabels=["No Default", "Default"],
                    yticklabels=["No Default", "Default"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        st.pyplot(fig)

    with col_right:
        st.markdown("**Classification Report**")
        report = classification_report(
            y_true, preds, target_names=["No Default", "Default"], output_dict=True
        )
        st.dataframe(pd.DataFrame(report).transpose().round(3), use_container_width=True)


if model_choice == "All Models (compare)":
    if has_labels:
        st.subheader("📈 Live evaluation metrics on your uploaded data (all models)")
        rows = []
        for name in models:
            preds, proba = predict(name)
            rows.append({
                "ML Model Name": name,
                "Accuracy": accuracy_score(y_true, preds),
                "AUC": roc_auc_score(y_true, proba),
                "Precision": precision_score(y_true, preds),
                "Recall": recall_score(y_true, preds),
                "F1": f1_score(y_true, preds),
                "MCC": matthews_corrcoef(y_true, preds),
            })
        live_df = pd.DataFrame(rows)
        st.dataframe(
            live_df.style.format({c: "{:.4f}" for c in live_df.columns if c != "ML Model Name"}),
            use_container_width=True,
        )
        best_model = live_df.loc[live_df["MCC"].idxmax(), "ML Model Name"]
        st.info(f"🏆 Best performing model on this data (by MCC): **{best_model}**")
    else:
        st.warning(f"Upload data with a `{TARGET_COL}` column to compare live metrics across all models.")

    tabs = st.tabs(list(models.keys()))
    for tab, name in zip(tabs, models.keys()):
        with tab:
            show_single_model(name)
else:
    show_single_model(model_choice)
