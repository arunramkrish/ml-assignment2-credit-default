# Credit Card Default Prediction — Classification Model Comparison

**Name:** Arun Kumar K
**BITS ID No.:** 2022AA05152
**Program:** M.Tech in AI/ML (WILP)
**Course:** Machine Learning — Assignment 2

## a. Problem Statement

Credit card issuers need to anticipate which clients are likely to default on
their payment in the following month so they can manage credit risk proactively
(e.g. adjusting credit limits, flagging accounts for review). This project frames
that need as a **binary classification problem**: given a client's demographic
profile and their billing/repayment history over the preceding six months,
predict whether they will **default on their credit card payment next month**
(`1` = default, `0` = no default).

Five classification models are trained on the same dataset and compared using six
standard evaluation metrics, and the results are exposed through an interactive
Streamlit web application.

## b. Dataset Description

- **Name:** Default of Credit Card Clients Dataset
- **Source:** UCI Machine Learning Repository ([Dataset #350](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)) — also mirrored on Kaggle.
- **Domain / Region:** Credit card clients in Taiwan, April–September 2005.
- **Instances:** 30,000
- **Features:** 23 (after dropping the `ID` column), all numeric:
  - **Demographic:** `LIMIT_BAL` (credit limit), `SEX`, `EDUCATION`, `MARRIAGE`, `AGE`
  - **Repayment status, last 6 months:** `PAY_0`, `PAY_2`–`PAY_6`
  - **Bill statement amount, last 6 months:** `BILL_AMT1`–`BILL_AMT6`
  - **Previous payment amount, last 6 months:** `PAY_AMT1`–`PAY_AMT6`
- **Target:** `default payment next month` (binary: `1` = default, `0` = no default)
- **Class balance:** 23,364 no-default (77.9%) vs. 6,636 default (22.1%) — moderately imbalanced, which is reflected in the metric choices below (accuracy alone is not sufficient, hence AUC, F1 and MCC are also reported).
- **Missing values:** None.
- **Train/test split:** 80% train (24,000 rows) / 20% test (6,000 rows), stratified on the target. The held-out test split is saved as `test_data.csv` and is what the Streamlit app expects for upload.

## c. GitHub Repository Link

[https://github.com/arunramkrish/ml-assignment2-credit-default](https://github.com/arunramkrish/ml-assignment2-credit-default)

Repository contains: `app.py`, `train_models.py`, `requirements.txt`, this `README.md`, `test_data.csv`, and `model/` (all 5 trained models + scaler + metadata).

## d. Models Used

All 5 models were trained on the same 80% training split and evaluated on the
same held-out 20% test split (6,000 rows).

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.8077 | 0.7076 | 0.6868 | 0.2396 | 0.3553 | 0.3244 |
| Decision Tree | 0.8163 | 0.7450 | 0.6543 | 0.3595 | 0.4640 | 0.3881 |
| kNN | 0.8065 | 0.7327 | 0.6153 | 0.3338 | 0.4328 | 0.3507 |
| Naive Bayes | 0.4160 | 0.6516 | 0.2496 | 0.8176 | 0.3824 | 0.1111 |
| Random Forest (Ensemble) | 0.8182 | 0.7740 | 0.6691 | 0.3519 | 0.4612 | 0.3916 |

*(Exact values are also written to `model/metrics_comparison.csv` by `train_models.py` and are reproducible — see that script; `random_state=42` throughout.)*

### Observations on model performance

| ML Model Name | Observation about model performance |
|---|---|
| Logistic Regression | Highest precision after Random Forest, but by far the lowest recall (0.24) of the four non-Naive-Bayes models — it misses roughly 3 out of 4 actual defaulters. As a linear model it can't capture non-linear interactions between the repayment-history features (e.g. `PAY_0` combined with `BILL_AMT` trends) and default risk, which caps its ability to separate the minority class. Useful as an interpretable baseline, but the weakest balanced performer (lowest F1/MCC among the top 4). |
| Decision Tree | A clear step up from Logistic Regression in Recall (0.36) and F1 (0.46) by learning threshold-style rules (e.g. `PAY_0 > 1`) that capture non-linear risk patterns directly. Depth was capped at 6 to control overfitting; a fully-grown tree would likely show higher training accuracy but worse generalization. Second-best MCC. |
| kNN | Middle-of-the-pack across every metric. Performance depends heavily on feature scaling (applied here via `StandardScaler`) and is diluted by class imbalance — with ~78% of neighbors typically "no default," a query point needs a strong local signal to be classified as a defaulter, which caps recall similarly to Logistic Regression but a bit better after scaling. |
| Naive Bayes | Lowest accuracy (0.42) but by far the highest recall (0.82) — it flags far more clients as defaulters than any other model. This happens because Gaussian Naive Bayes assumes features are conditionally independent given the class, an assumption that's badly violated here (bill amounts across 6 months are highly correlated with each other), inflating the estimated likelihood of the default class and pushing many false positives. It's the clearest illustration of the precision/recall trade-off in this comparison: valuable only if the cost of missing a true defaulter is much higher than the cost of a false alarm. |
| Random Forest (Ensemble) | Best model overall — highest Accuracy (0.818), AUC (0.774), and MCC (0.392). By averaging many decorrelated decision trees, it keeps the Decision Tree's ability to model non-linear interactions while reducing the variance/overfitting a single tree is prone to, giving the most balanced precision/recall trade-off of all 5 models. |
| **Overall Winner for your dataset?** | **Random Forest (Ensemble)** — it leads on Accuracy, AUC, *and* MCC (the metric most robust to class imbalance), so it's the winner both on raw performance and on the metric best suited to this moderately imbalanced dataset. |

## Project Structure

```
project-folder/
│-- app.py                  # Streamlit app
│-- train_models.py         # Trains all 5 models, computes metrics, saves artifacts
│-- requirements.txt
│-- README.md
│-- test_data.csv           # Held-out 20% test split (upload this into the app)
│-- data/
│   └── raw_default_of_credit_card_clients.csv
│-- model/
│   ├── logistic_regression.joblib
│   ├── decision_tree.joblib
│   ├── knn.joblib
│   ├── naive_bayes.joblib
│   ├── random_forest.joblib
│   ├── scaler.joblib
│   ├── feature_names.json
│   ├── scaled_models.json
│   └── metrics_comparison.csv
```

## How to Run Locally

```bash
pip install -r requirements.txt
python train_models.py   # regenerates model/ artifacts and test_data.csv
streamlit run app.py
```

## Streamlit App Features

- CSV upload (upload `test_data.csv` or any CSV with the same 23 feature columns)
- Model selection dropdown (single model, or "All Models" side-by-side comparison)
- Live evaluation metrics (Accuracy, AUC, Precision, Recall, F1, MCC) computed on the uploaded data
- Confusion matrix heatmap and full classification report per model

## Live Streamlit App Link

[https://ml-assignment2-credit-default-2022aa05152.streamlit.app/](https://ml-assignment2-credit-default-2022aa05152.streamlit.app/)
