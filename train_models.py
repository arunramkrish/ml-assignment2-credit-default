"""
train_models.py
----------------
Trains 5 classification models on the UCI "Default of Credit Card Clients" dataset,
evaluates them with 6 metrics, and saves:
  - trained models -> model/*.joblib
  - fitted scaler   -> model/scaler.joblib
  - held-out test split -> test_data.csv (also used by the Streamlit app)
  - metrics comparison table -> model/metrics_comparison.csv

Run: python train_models.py
"""

import json
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

RANDOM_STATE = 42
DATA_PATH = "data/raw_default_of_credit_card_clients.csv"
TARGET_COL = "default payment next month"

# ---------------------------------------------------------------------------
# 1. Load & clean data
# ---------------------------------------------------------------------------
# The UCI export has two header rows: a blank/X-numbered row, then real names.
df = pd.read_csv(DATA_PATH, skiprows=1)
df = df.drop(columns=["ID"])

# Sanity checks against assignment minimums
assert df.shape[0] >= 500, "Dataset must have at least 500 instances"
assert df.shape[1] - 1 >= 12, "Dataset must have at least 12 features"

X = df.drop(columns=[TARGET_COL])
y = df[TARGET_COL].astype(int)

FEATURE_NAMES = X.columns.tolist()

# ---------------------------------------------------------------------------
# 2. Train / test split (stratified, 80/20)
# ---------------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
)

# Save the held-out test split as the deliverable test_data.csv
# (features + true label -> lets the Streamlit app compute real metrics on upload)
test_data = X_test.copy()
test_data[TARGET_COL] = y_test.values
test_data.to_csv("test_data.csv", index=False)
print(f"Saved test_data.csv with shape {test_data.shape}")

# ---------------------------------------------------------------------------
# 3. Scale features (needed for Logistic Regression & kNN; harmless for others)
# ---------------------------------------------------------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
joblib.dump(scaler, "model/scaler.joblib")

# ---------------------------------------------------------------------------
# 4. Define models
# ---------------------------------------------------------------------------
models = {
    "Logistic Regression": {
        "model": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
        "scaled": True,
    },
    "Decision Tree": {
        "model": DecisionTreeClassifier(max_depth=6, random_state=RANDOM_STATE),
        "scaled": False,
    },
    "kNN": {
        "model": KNeighborsClassifier(n_neighbors=15),
        "scaled": True,
    },
    "Naive Bayes": {
        "model": GaussianNB(),
        "scaled": False,
    },
    "Random Forest (Ensemble)": {
        "model": RandomForestClassifier(
            n_estimators=300, max_depth=10, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "scaled": False,
    },
}

FILE_SAFE = {
    "Logistic Regression": "logistic_regression",
    "Decision Tree": "decision_tree",
    "kNN": "knn",
    "Naive Bayes": "naive_bayes",
    "Random Forest (Ensemble)": "random_forest",
}

# ---------------------------------------------------------------------------
# 5. Train, evaluate, save
# ---------------------------------------------------------------------------
results = []
for name, cfg in models.items():
    model = cfg["model"]
    if cfg["scaled"]:
        Xtr, Xte = X_train_scaled, X_test_scaled
    else:
        Xtr, Xte = X_train.values, X_test.values

    model.fit(Xtr, y_train)
    y_pred = model.predict(Xte)
    y_proba = model.predict_proba(Xte)[:, 1]

    metrics = {
        "ML Model Name": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "AUC": roc_auc_score(y_test, y_proba),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1": f1_score(y_test, y_pred),
        "MCC": matthews_corrcoef(y_test, y_pred),
    }
    results.append(metrics)

    joblib.dump(model, f"model/{FILE_SAFE[name]}.joblib")
    print(f"{name:28s} | " + " | ".join(f"{k}={v:.4f}" for k, v in metrics.items() if k != "ML Model Name"))

# ---------------------------------------------------------------------------
# 6. Save comparison table
# ---------------------------------------------------------------------------
results_df = pd.DataFrame(results)
results_df.to_csv("model/metrics_comparison.csv", index=False)

with open("model/feature_names.json", "w") as f:
    json.dump(FEATURE_NAMES, f)

with open("model/scaled_models.json", "w") as f:
    json.dump({name: cfg["scaled"] for name, cfg in models.items()}, f)

print("\nComparison table:")
print(results_df.to_string(index=False))
print("\nAll models, scaler, feature metadata, test_data.csv, and metrics saved.")
