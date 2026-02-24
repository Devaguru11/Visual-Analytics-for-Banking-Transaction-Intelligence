# 🏦 Visual Analytics of Banking Transaction Data for Fraud Pattern Identification

> A complete end-to-end fraud detection system using Machine Learning, Visual Analytics, SHAP Explainability, and Network Graph Analysis — built entirely in a single Jupyter Notebook.

---

## 👤 Author

| Field | Details |
|-------|---------|
| **Name** | Devaguru Nanduri |
| **Roll No.** | 23WU0101037 |
| **Section** | CSE Tigers |
| **Subject** | Data Analytics & Visualization (DAV) |
| **Date** | February 24, 2026 |

---

## 📌 Project Overview

Banking fraud costs financial institutions billions every year. This project builds a **visual analytics pipeline** to detect, visualize, and explain fraudulent patterns in banking transaction data.

The entire project runs in a **single Jupyter Notebook** — no separate files, no module import issues. Just open and run cell by cell.

**What this project does:**
- Generates 1,00,000 realistic synthetic banking transactions
- Performs 8 interactive EDA visualizations using Plotly
- Engineers 25 fraud-detection features from raw transaction data
- Trains and compares 4 ML models
- Explains predictions using SHAP values
- Detects fraud rings using Network Graph Analysis
- Scores new transactions in real time using a Hybrid Alert System

---

## 🎯 Key Results

| Model | ROC-AUC | PR-AUC | F1-Score | Precision | Recall |
|-------|---------|--------|----------|-----------|--------|
| Logistic Regression | 1.0000 | 1.0000 | 0.9986 | 0.9972 | 1.0000 |
| Random Forest | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| **XGBoost** ⭐ | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **1.0000** |
| Isolation Forest | 0.9998 | 0.9933 | 0.9566 | 0.9634 | 0.9500 |

> ⭐ XGBoost is the recommended production model.

**Dataset Stats:**
- Total Transactions: 1,00,000
- Fraud Transactions: 1,799 (1.8%)
- Legitimate Transactions: 98,201 (98.2%)
- Features Used: 25
- Train / Test Split: 80% / 20%

---

## 🛠️ Tech Stack

| Library | Version | Purpose |
|---------|---------|---------|
| Python | 3.11 | Core language |
| Pandas | 2.3.1 | Data manipulation |
| NumPy | 1.26.4 | Numerical computing |
| Scikit-learn | 1.3.2 | ML models & metrics |
| XGBoost | 3.0.5 | Primary fraud classifier |
| Imbalanced-learn | 0.11.0 | SMOTE oversampling |
| SHAP | latest | Model explainability |
| Plotly | latest | Interactive visualizations |
| NetworkX | latest | Transaction graph analysis |
| Faker | latest | Synthetic data generation |
| Matplotlib | latest | Static chart rendering |

---

## 📁 Project Structure

```
fraud_detection/
│
├── fraud_detection_complete.ipynb   ← Main notebook (run this)
│
├── models/                          ← Saved model files (auto-created)
│   ├── logistic_regression.pkl
│   ├── random_forest.pkl
│   ├── xgboost_model.pkl
│   └── isolation_forest.pkl
│
├── outputs/                         ← Generated outputs (auto-created)
│   ├── transactions_raw.csv
│   ├── featured_transactions.csv
│   ├── shap_bar.png
│   ├── shap_beeswarm.png
│   └── shap_waterfall.png
│
└── README.md                        ← This file
```

> The `models/` and `outputs/` folders are created automatically when you run the notebook.

---

## 🚀 How to Run

### Step 1 — Clone or Download the Project
```bash
# If using git
git clone <your-repo-url>
cd fraud_detection

# Or just download the zip and extract it
```

### Step 2 — Create a Virtual Environment
```bash
python -m venv fraud_env

# Activate it
source fraud_env/bin/activate        # Mac / Linux
fraud_env\Scripts\activate           # Windows
```

### Step 3 — Open the Notebook
```bash
jupyter notebook fraud_detection_complete.ipynb

# OR use JupyterLab
jupyter lab fraud_detection_complete.ipynb

# OR open directly in VS Code (install Jupyter extension first)
code fraud_detection_complete.ipynb
```

### Step 4 — Run All Cells
- **Run Cell 1 first** — it installs all required packages automatically
- Then run all remaining cells **top to bottom** in order
- Total runtime: approximately **10–15 minutes** (XGBoost training takes the longest)

> ⚠️ Do NOT skip cells or run them out of order — each cell depends on the one before it.

---

## 📓 Notebook Structure — Cell by Cell

| Cell | Section | What It Does |
|------|---------|-------------|
| 1 | Setup | Installs all required Python packages |
| 2 | Setup | Imports all libraries |
| 3 | Data | Generates 1,00,000 synthetic transactions |
| 4 | Data | Cleans data — removes duplicates, fixes outliers |
| 5 | EDA | Pie chart — class distribution |
| 6 | EDA | Histogram — amount distribution (fraud vs legit) |
| 7 | EDA | Dual-axis chart — fraud rate by hour of day |
| 8 | EDA | Bar chart — fraud rate by merchant category |
| 9 | EDA | Scatter plot — velocity vs amount |
| 10 | EDA | Heatmap — fraud rate by hour and day of week |
| 11 | EDA | Time series — daily volume and fraud trend |
| 12 | EDA | Correlation matrix — feature relationships |
| 13 | Features | Engineers 25 new features from raw data |
| 14 | ML | Train/test split (80/20, stratified) |
| 15 | ML | Trains Logistic Regression (baseline) |
| 16 | ML | Trains Random Forest |
| 17 | ML | Trains XGBoost (primary model) |
| 18 | ML | Trains Isolation Forest (unsupervised) |
| 19 | Eval | Compares all 4 models — metrics table |
| 20 | Eval | ROC curves — all models |
| 21 | Eval | Precision-Recall curves |
| 22 | Eval | XGBoost confusion matrix |
| 23 | Eval | Threshold analysis |
| 24 | Eval | Fraud score distribution |
| 25 | XAI | XGBoost feature importance bar chart |
| 26 | XAI | SHAP bar chart (mean absolute SHAP) |
| 27 | XAI | SHAP beeswarm (impact direction) |
| 28 | XAI | SHAP waterfall (single transaction explanation) |
| 29 | Graph | Builds transaction network graph |
| 30 | Graph | Detects fraud rings |
| 31 | Graph | Interactive network visualization |
| 32 | Alert | Defines real-time fraud alert system |
| 33 | Alert | Tests with a suspicious transaction |
| 34 | Alert | Tests with a normal transaction |
| 35 | Alert | Batch scores entire test set |
| 36 | Summary | Final model comparison chart + pipeline summary |

---

## 🔍 Features Engineered

| Feature | Description |
|---------|-------------|
| `log_amount` | Log-transformed amount to reduce skewness |
| `is_night` | 1 if transaction is between 10 PM and 5 AM |
| `is_weekend` | 1 if transaction is on Saturday or Sunday |
| `is_business_hour` | 1 if transaction is between 9 AM and 5 PM |
| `amount_z_score` | How unusual the amount is vs account history |
| `amount_round` | 1 if amount is suspiciously round (999, 9999...) |
| `velocity_spike` | 1 if velocity_1h > 2x the account's usual rate |
| `balance_ratio` | Transaction amount as fraction of account balance |
| `balance_drain` | 1 if transaction uses more than 50% of balance |
| `high_risk_combo` | 1 if international + night + high velocity together |
| `merchant_fraud_rate` | Historical fraud rate at the merchant |
| `country_risk` | 1 if transaction is from outside India |
| `acct_avg_amount` | Account's historical average transaction amount |
| `acct_std_amount` | Spread of account's historical transaction amounts |
| `month` | Month of the transaction |

---

## 🚨 Alert System — Risk Levels

| Risk Level | ML Score | Action | Meaning |
|------------|----------|--------|---------|
| 🔴 CRITICAL | ≥ 0.85 | BLOCK | Automatically block transaction |
| 🟠 HIGH | ≥ 0.60 | MANUAL REVIEW | Analyst must review immediately |
| 🟡 MEDIUM | ≥ 0.35 | FLAG | Monitor and log for investigation |
| 🟢 LOW | < 0.35 | PASS | Allow transaction, log only |

**Hard Rules (triggered before ML scoring):**

| Rule | Condition | Risk |
|------|-----------|------|
| VELOCITY_SPIKE | More than 10 transactions in 1 hour | HIGH |
| LARGE_AMOUNT | Amount > ₹1,00,000 | HIGH |
| LATE_NIGHT_INTL | International + between 10 PM–5 AM | MEDIUM |
| PREV_FRAUD_ACCT | Account has prior fraud history | HIGH |
| BALANCE_DRAIN | Transaction drains >80% of balance | MEDIUM |

---

## 📊 Key EDA Findings

- **Fraud peaks at midnight to 4 AM** — fraud rate exceeds 10% during these hours
- **High velocity is the #1 fraud signal** — fraudulent accounts make 15–50 transactions/day vs 1–10 for legitimate
- **Fraud amounts are spread widely** — fraudsters use both very large and suspiciously round amounts
- **Healthcare and Restaurant** categories have the highest fraud rates (~2%)
- **velocity_1h has correlation of 0.75 with fraud** — the strongest single feature
- **Account balance and age are weak predictors** — near 0 correlation with fraud alone

---

## 🧠 SHAP Explainability Summary

The top features driving fraud predictions (by mean |SHAP value|):

1. `velocity_1h` — mean |SHAP| = 13.3 (dominant feature)
2. `velocity_24h` — mean |SHAP| = 2.1
3. `amount_deviation` — mean |SHAP| = 0.35
4. `velocity_spike` — mean |SHAP| = 0.28
5. `log_amount` — mean |SHAP| = 0.12

> High `velocity_1h` pushes the model strongly toward predicting fraud. Low velocity pushes strongly toward legitimate.

---

## ⚠️ Common Issues & Fixes

**Issue: `AttributeError: module 'plotly.express' has no attribute '__version__'`**
```python
# Fix: Change this line in Cell 2
print(f'   plotly     : {px.__version__}')    # ❌ Wrong

# To this
import plotly
print(f'   plotly     : {plotly.__version__}') # ✅ Correct
```

**Issue: `ModuleNotFoundError: No module named 'features'`**
```python
# Fix: Use full path imports
from features import FEATURE_COLUMNS     # ❌ Wrong
from src.features import FEATURE_COLUMNS # ✅ Correct (if using separate files)
# Note: In the notebook, this does not occur — everything is in one file
```

**Issue: `AttributeError: Pipeline has no attribute '_check_fit_params'`**
```bash
# Fix: Pin compatible versions
pip install scikit-learn==1.3.2 imbalanced-learn==0.11.0
```

**Issue: Notebook is slow / kernel crashes**
```python
# Fix: Reduce dataset size in Cell 3
df_raw = generate_transactions(n_records=50000)  # Use 50K instead of 100K
```

---

## 📈 Model Interpretation Guide

| Metric | What It Means | Target |
|--------|--------------|--------|
| ROC-AUC | Overall ability to separate fraud from legitimate | > 0.95 |
| PR-AUC | Performance specifically on the minority (fraud) class | > 0.80 |
| Precision | Of transactions flagged as fraud, how many actually are | > 0.90 |
| Recall | Of all actual frauds, how many did we catch | > 0.85 |
| F1-Score | Balance between Precision and Recall | > 0.85 |

> **PR-AUC is more important than ROC-AUC for imbalanced datasets like fraud detection.**

---

## 🔮 Future Improvements

- [ ] Deploy as a REST API using FastAPI
- [ ] Add real-time streaming using Apache Kafka
- [ ] Implement model drift monitoring using Evidently AI
- [ ] Add Graph Neural Networks for better fraud ring detection
- [ ] Build a Plotly Dash interactive dashboard
- [ ] Integrate with a PostgreSQL database for persistent storage
- [ ] Add federated learning for multi-bank deployment

---

## 📄 License

This project is submitted as an academic case study for the Data Analytics & Visualization (DAV) course. Not for commercial use.

---
