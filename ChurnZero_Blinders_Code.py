# =============================================================================
# ChurnZero Hackathon – Team Blinders – IIT Kharagpur
# Customer Churn Prediction: End-to-End Pipeline
# =============================================================================
# Model:    LightGBM + XGBoost ensemble (5-fold stratified CV)
# Metric:   PR-AUC (primary), F1 (secondary)
# Cost:     FN = ₹40,000 | FP = ₹500  →  threshold optimised for min cost
# =============================================================================

import pandas as pd
import numpy as np
import json
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    average_precision_score, f1_score,
    precision_recall_curve, confusion_matrix
)
import lightgbm as lgb
import xgboost as xgb

# ── 0. Configuration ──────────────────────────────────────────────────────────
TRAIN_PATH  = "ChurnZero_dataset_v1.csv"
TEST_PATH   = "ChurnZero_test_v1.csv"
OUTPUT_PATH = "ChurnZero_Blinders_Predictions.csv"
RANDOM_SEED = 42
N_FOLDS     = 5
FN_COST     = 40_000   # Cost of missing a churner (False Negative)
FP_COST     = 500      # Cost of false alarm (False Positive)

# ── 1. Load Data ──────────────────────────────────────────────────────────────
print("=" * 60)
print("STEP 1: Loading data")
train = pd.read_csv(TRAIN_PATH)
test  = pd.read_csv(TEST_PATH)
print(f"  Train: {train.shape}  |  Test: {test.shape}")
print(f"  Churn rate: {train['churn'].mean():.4f} ({train['churn'].sum()} churners)")

TARGET  = "churn"
ID_COL  = "customer_id"
y       = train[TARGET]
test_ids = test[ID_COL]

# ── 2. Feature Engineering ────────────────────────────────────────────────────
print("\nSTEP 2: Feature engineering")

def engineer_features(df):
    """Create 10 composite behavioural features to improve signal quality."""
    df = df.copy()

    # Engagement score: combines all digital activity signals
    df["engagement_score"] = (
        df["mobile_app_login_count"].fillna(0)
        + df["website_login_count"].fillna(0)
        + df["upi_transaction_count"].fillna(0)
        + df["digital_transaction_ratio"].fillna(0) * 10
    )

    # Financial stress: weighted sum of credit / loan risk indicators
    df["financial_stress"] = (
        df["credit_utilization_ratio"].fillna(0)
        + df["late_credit_card_payment_count"].fillna(0) * 2
        + df["emi_payment_delay_count"].fillna(0) * 2
        + df["loan_default_risk_score"].fillna(0)
    )

    # Recency of any activity (max = most dormant)
    df["days_since_active"] = df[[
        "last_login_days", "last_contacted_days", "account_inactive_days"
    ]].max(axis=1)

    # Product breadth (single strongest structural retention factor)
    product_flags = [
        "savings_account_flag", "current_account_flag", "credit_card_flag",
        "personal_loan_flag", "home_loan_flag", "auto_loan_flag",
        "fixed_deposit_flag", "investment_product_flag",
        "insurance_product_flag", "demat_account_flag",
    ]
    df["product_count"] = df[product_flags].fillna(0).sum(axis=1)

    # Balance health: balance level adjusted for decline momentum
    df["balance_health"] = (
        df["avg_monthly_balance"].fillna(0)
        - df["balance_decline_percentage"].fillna(0) * 100
    )

    # Complaint severity: weighted by unresolved and escalations
    df["complaint_severity"] = (
        df["total_complaints"].fillna(0)
        * df["unresolved_complaint_count"].fillna(0)
        + df["escalation_count"].fillna(0) * 3
    )

    # Campaign response rate: how engaged is the customer with outreach?
    df["campaign_response_rate"] = (
        df["campaign_response_count"].fillna(0)
        / (df["campaign_received_count"].fillna(0) + 1)
    )

    # Debt-to-balance: leverage relative to liquid assets
    df["debt_balance_ratio"] = (
        df["loan_outstanding_amount"].fillna(0)
        / (df["avg_monthly_balance"].fillna(0).abs() + 1)
    )

    # Satisfaction composite: blend of score and NPS
    df["satisfaction_composite"] = (
        df["satisfaction_score"].fillna(5)
        + df["nps_score"].fillna(5) / 10
    )

    # Income utilisation: spending pressure relative to earnings
    df["income_utilization"] = (
        df["credit_card_spend"].fillna(0)
        / (df["annual_income"].fillna(1) + 1)
    )

    return df

train = engineer_features(train)
test  = engineer_features(test)
print(f"  Features after engineering: {train.shape[1] - 2}")  # excl. target & id

# ── 3. Preprocessing ──────────────────────────────────────────────────────────
print("\nSTEP 3: Preprocessing")
drop_cols = [TARGET, ID_COL]

# Identify categorical columns
cat_cols = train.select_dtypes(include=["object"]).columns.tolist()
cat_cols = [c for c in cat_cols if c not in drop_cols]
print(f"  Categorical columns: {len(cat_cols)}")

# Label encode using combined train+test vocabulary (prevents unseen-label error)
les = {}
for col in cat_cols:
    le = LabelEncoder()
    combined = pd.concat([train[col], test[col]]).astype(str).fillna("Unknown")
    le.fit(combined)
    train[col] = le.transform(train[col].astype(str).fillna("Unknown"))
    test[col]  = le.transform(test[col].astype(str).fillna("Unknown"))
    les[col] = le

feature_cols = [c for c in train.columns if c not in drop_cols]
X      = train[feature_cols]
X_test = test[feature_cols]

# Median imputation (4,541 nulls; no leakage – fit on train only)
train_medians = X.median()
X      = X.fillna(train_medians)
X_test = X_test.fillna(train_medians)

print(f"  Final feature count: {X.shape[1]}")
print(f"  Nulls remaining – train: {X.isnull().sum().sum()}, test: {X_test.isnull().sum().sum()}")

# ── 4. Model Configuration ────────────────────────────────────────────────────
print("\nSTEP 4: Configuring models")

# Class imbalance weight (positive class is 5.22× rarer)
scale_pos_weight = (y == 0).sum() / (y == 1).sum()
print(f"  scale_pos_weight: {scale_pos_weight:.2f}")

lgb_params = dict(
    objective="binary",
    metric="average_precision",
    n_estimators=1000,
    learning_rate=0.05,
    num_leaves=63,
    max_depth=-1,
    min_child_samples=20,
    feature_fraction=0.8,
    bagging_fraction=0.8,
    bagging_freq=5,
    reg_alpha=0.1,
    reg_lambda=0.1,
    scale_pos_weight=scale_pos_weight,
    n_jobs=-1,
    verbose=-1,
    random_state=RANDOM_SEED,
)

xgb_params = dict(
    objective="binary:logistic",
    eval_metric="aucpr",
    n_estimators=1000,
    learning_rate=0.05,
    max_depth=6,
    min_child_weight=5,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=0.1,
    reg_lambda=1.0,
    scale_pos_weight=scale_pos_weight,
    n_jobs=-1,
    verbosity=0,
    random_state=RANDOM_SEED,
)

# ── 5. Cross-Validated Training ───────────────────────────────────────────────
print(f"\nSTEP 5: {N_FOLDS}-fold stratified cross-validation")

skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_SEED)

oof_lgb  = np.zeros(len(X))
oof_xgb  = np.zeros(len(X))
test_lgb = np.zeros(len(X_test))
test_xgb = np.zeros(len(X_test))
fi_lgb   = np.zeros(X.shape[1])

for fold, (tr_idx, val_idx) in enumerate(skf.split(X, y)):
    X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
    y_tr, y_val = y.iloc[tr_idx], y.iloc[val_idx]

    # --- LightGBM ---
    m_lgb = lgb.LGBMClassifier(**lgb_params)
    m_lgb.fit(
        X_tr, y_tr,
        eval_set=[(X_val, y_val)],
        callbacks=[
            lgb.early_stopping(50, verbose=False),
            lgb.log_evaluation(-1),
        ],
    )
    oof_lgb[val_idx]  = m_lgb.predict_proba(X_val)[:, 1]
    test_lgb         += m_lgb.predict_proba(X_test)[:, 1] / N_FOLDS
    fi_lgb           += m_lgb.feature_importances_ / N_FOLDS

    # --- XGBoost ---
    m_xgb = xgb.XGBClassifier(**xgb_params)
    m_xgb.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
    oof_xgb[val_idx]  = m_xgb.predict_proba(X_val)[:, 1]
    test_xgb         += m_xgb.predict_proba(X_test)[:, 1] / N_FOLDS

    ap_lgb = average_precision_score(y_val, oof_lgb[val_idx])
    ap_xgb = average_precision_score(y_val, oof_xgb[val_idx])
    print(f"  Fold {fold+1}:  LGB PR-AUC = {ap_lgb:.4f}  |  XGB PR-AUC = {ap_xgb:.4f}")

# ── 6. Blend OOF + Test Predictions ──────────────────────────────────────────
print("\nSTEP 6: Blending predictions (55% LGB + 45% XGB)")
oof_blend  = 0.55 * oof_lgb  + 0.45 * oof_xgb
test_blend = 0.55 * test_lgb + 0.45 * test_xgb

pr_auc = average_precision_score(y, oof_blend)
print(f"  Blend OOF PR-AUC: {pr_auc:.4f}")

# ── 7. Cost-Optimal Threshold ─────────────────────────────────────────────────
print("\nSTEP 7: Optimising decision threshold for minimum business cost")
_, _, thresholds = precision_recall_curve(y, oof_blend)

best_thresh, best_cost = 0.5, float("inf")
for thresh in thresholds:
    preds = (oof_blend >= thresh).astype(int)
    cm = confusion_matrix(y, preds)
    tn, fp, fn, tp = cm.ravel()
    cost = fn * FN_COST + fp * FP_COST
    if cost < best_cost:
        best_cost   = cost
        best_thresh = thresh

print(f"  Optimal threshold: {best_thresh:.4f}")
print(f"  Total optimised cost: ₹{best_cost:,}")

# ── 8. Final Metrics ──────────────────────────────────────────────────────────
print("\nSTEP 8: Evaluation on OOF predictions")
oof_final = (oof_blend >= best_thresh).astype(int)
f1  = f1_score(y, oof_final)
cm  = confusion_matrix(y, oof_final)
tn, fp, fn, tp = cm.ravel()

print(f"  PR-AUC : {pr_auc:.4f}")
print(f"  F1     : {f1:.4f}")
print(f"  Confusion Matrix:")
print(f"    TN={tn}  FP={fp}")
print(f"    FN={fn}  TP={tp}")

# ── 9. Feature Importance ─────────────────────────────────────────────────────
fi_df = (
    pd.DataFrame({"feature": feature_cols, "importance": fi_lgb})
    .sort_values("importance", ascending=False)
)
print("\nSTEP 9: Top 15 features (LightGBM importance, avg across folds):")
print(fi_df.head(15).to_string(index=False))

# ── 10. Generate & Save Predictions ──────────────────────────────────────────
print("\nSTEP 10: Generating predictions for test set")
test_preds_binary = (test_blend >= best_thresh).astype(int)

output = pd.DataFrame({
    "customer_id":       test_ids.values,
    "churn_prediction":  test_preds_binary,
    "churn_probability": test_blend.round(6),
})

assert len(output) == 2026,           "Row count mismatch!"
assert output.isnull().sum().sum() == 0, "Nulls found in output!"
assert set(output["churn_prediction"].unique()).issubset({0, 1}), "Invalid prediction values!"
assert output["churn_probability"].between(0, 1).all(), "Probabilities out of range!"

output.to_csv(OUTPUT_PATH, index=False)
print(f"  Saved: {OUTPUT_PATH}")
print(f"  Rows: {len(output)}")
print(f"  Churners predicted: {test_preds_binary.sum()} ({test_preds_binary.mean():.1%})")
print(f"  Probability range: [{test_blend.min():.4f}, {test_blend.max():.4f}]")

print("\n" + "=" * 60)
print("PIPELINE COMPLETE")
print(f"  PR-AUC  : {pr_auc:.4f}")
print(f"  F1 Score: {f1:.4f}")
print(f"  Threshold: {best_thresh:.4f}")
print(f"  Business cost: ₹{best_cost:,}")
print("=" * 60)
