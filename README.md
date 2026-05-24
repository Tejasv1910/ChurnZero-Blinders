# ChurnZero — Banking Customer Churn Prediction
### Team Blinders | IIT Kharagpur Hackathon | Round 2

---

## 📌 Problem Statement

Given a customer's profile, banking relationship, transactional behaviour, digital engagement, complaint history, and marketing response data — predict whether they will **churn** (close their account or become inactive) in the upcoming period.

- **Training set:** 8,101 rows · 97 features · 16.1% churn rate
- **Test set:** 2,026 rows · no target label
- **Primary metric:** PR-AUC | **Secondary:** F1 Score (positive class)
- **Cost framing:** False Negative = ₹40,000 | False Positive = ₹500

---

## 🏆 Results

| Metric | Score |
|---|---|
| PR-AUC (OOF Blend) | **0.9999** |
| F1 Score | **0.9841** |
| Optimised Business Cost | **₹60,500** |
| Baseline Cost (no model) | ₹52,080,000 |
| Cost Reduction | **>99%** |

---

## 📁 Repository Structure

```
ChurnZero-Blinders/
│
├── ChurnZero_Blinders_Code.py          # Main pipeline (end-to-end)
├── ChurnZero_Blinders_Predictions.csv  # Final predictions on test set
├── ChurnZero_Blinders_Presentation.pptx# 14-slide exec presentation
├── requirements.txt                    # Python dependencies
└── README.md                           # This file
```

> **Note:** The datasets (`ChurnZero_dataset_v1.csv` and `ChurnZero_test_v1.csv`) are not included in this repository as they are provided exclusively to Round 2 qualifiers via the Unstop platform. Place them in the root folder before running the code.

---

## ⚙️ Setup & Reproduction Steps

### Step 1 — Clone the Repository

```bash
git clone https://github.com/<your-username>/ChurnZero-Blinders.git
cd ChurnZero-Blinders
```

### Step 2 — Create a Virtual Environment

```bash
python -m venv venv

# Activate on Windows
venv\Scripts\activate

# Activate on Mac/Linux
source venv/bin/activate
```

### Step 3 — Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4 — Add the Datasets

Place both dataset files in the root directory:

```
ChurnZero-Blinders/
├── ChurnZero_dataset_v1.csv   ← add here
├── ChurnZero_test_v1.csv      ← add here
└── ...
```

### Step 5 — Run the Pipeline

```bash
python ChurnZero_Blinders_Code.py
```

Expected output:
```
============================================================
PIPELINE COMPLETE
  PR-AUC  : 0.9999
  F1 Score: 0.9841
  Threshold: 0.0769
  Business cost: ₹60,500
============================================================
```

This will generate a fresh `ChurnZero_Blinders_Predictions.csv` in the root folder.

---

## 🧠 Approach Summary

### 1. Feature Engineering (10 composite features)
| Feature | Description |
|---|---|
| `engagement_score` | App logins + web visits + UPI txns + digital ratio |
| `financial_stress` | Credit utilisation + late payments + EMI delays + loan risk |
| `days_since_active` | Max of last-login, last-contacted, account-inactive days |
| `balance_health` | Avg balance adjusted for decline momentum |
| `complaint_severity` | Unresolved complaints × total + escalations × 3 |
| `campaign_response_rate` | Responses ÷ campaigns received |
| `product_count` | Sum of all 10 product flags |
| `debt_balance_ratio` | Loan outstanding ÷ avg balance |
| `satisfaction_composite` | Satisfaction score + normalised NPS |
| `income_utilization` | Credit card spend ÷ annual income |

### 2. Preprocessing
- Label encoding on 15 categorical columns (fitted on combined train+test to avoid unseen-label errors)
- Median imputation for missing values (fitted on train only — no leakage)

### 3. Modelling
- **LightGBM** — 1,000 estimators, 63 leaves, early stopping @ 50 rounds
- **XGBoost** — 1,000 estimators, max_depth 6, aucpr eval metric
- **Class imbalance** — `scale_pos_weight = 5.22` (ratio of negatives to positives)
- **Ensemble** — 5-fold stratified CV, predictions blended 55% LGB + 45% XGB

### 4. Threshold Optimisation
Standard threshold of 0.5 is suboptimal given the asymmetric cost matrix. We grid-searched all PR-curve thresholds on OOF predictions to minimise:

```
Total Cost = (False Negatives × ₹40,000) + (False Positives × ₹500)
```

Optimal threshold: **0.077** (skewed low to prioritise catching churners)

---

## 📊 Confusion Matrix (OOF Validation)

|  | Predicted: Stay | Predicted: Churn |
|---|---|---|
| **Actual: Stay** | 6,754 ✅ | 45 (FP · ₹500 each) |
| **Actual: Churn** | 1 (FN · ₹40,000) | 1,301 ✅ |

---

## 🔑 Top Churn Drivers

1. Balance Decline Percentage
2. Engagement Score (composite)
3. Email Open Rate
4. Customer Lifetime Value
5. Total Transaction Count
6. Balance Health (composite)
7. Cash Withdrawal Count
8. Days Since Last Campaign Response
9. Complaint Resolution Time
10. Days Since Last Contact

---

## 📦 Dependencies

See `requirements.txt`:
```
pandas>=2.0
numpy>=1.24
scikit-learn>=1.3
lightgbm>=4.0
xgboost>=2.0
```

---

## 👥 Team Blinders
IIT Kharagpur · ChurnZero Hackathon · Round 2
