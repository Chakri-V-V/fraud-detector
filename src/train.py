"""
train.py — XGBoost fraud detector with Optuna tuning + MLflow tracking
Run: python src/train.py
"""
import json
import pickle
import warnings
from pathlib import Path

import mlflow
import numpy as np
import optuna
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (average_precision_score, classification_report,
                             roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

MODELS_DIR = Path("models")
MODELS_DIR.mkdir(exist_ok=True)

# ── 1. Load & feature-engineer ────────────────────────────────────
def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Domain-driven interaction features
    df["attorney_no_police"]   = (df["attorney_involved"] == 1) & (df["police_report"] == 0)
    df["attorney_no_police"]   = df["attorney_no_police"].astype(int)
    df["claim_per_policy_age"] = df["claim_amount"] / (df["policy_age_months"] + 1)
    df["lag_x_attorney"]       = df["report_lag_days"] * df["attorney_involved"]
    df["high_claim"]           = (df["claim_amount"] > df["claim_amount"].quantile(0.80)).astype(int)
    mean_cl = df["claim_amount"].mean(); std_cl = df["claim_amount"].std()
    df["claim_zscore"]         = (df["claim_amount"] - mean_cl) / std_cl
    return df

raw = pd.read_csv("data/claims.csv")
df  = build_features(raw)

NUMERIC_FEATS = [
    "report_lag_days", "claim_amount", "attorney_involved", "police_report",
    "num_witnesses", "prior_claims", "policy_age_months", "deductible",
    "attorney_no_police", "claim_per_policy_age", "lag_x_attorney",
    "high_claim", "claim_zscore",
]
CAT_FEATS = ["policy_type", "incident_type"]
ALL_FEATS = NUMERIC_FEATS + CAT_FEATS
TARGET    = "fraud_label"

X = df[ALL_FEATS]
y = df[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ── 2. Preprocessor ───────────────────────────────────────────────
preprocessor = ColumnTransformer([
    ("num", "passthrough", NUMERIC_FEATS),
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_FEATS),
])

X_train_t = preprocessor.fit_transform(X_train)
X_test_t  = preprocessor.transform(X_test)

cat_names = preprocessor.named_transformers_["cat"].get_feature_names_out(CAT_FEATS).tolist()
feature_names = NUMERIC_FEATS + cat_names

# ── 3. Optuna tuning ──────────────────────────────────────────────
scale_pos = int((y_train == 0).sum() / (y_train == 1).sum())

def objective(trial):
    params = dict(
        n_estimators      = trial.suggest_int("n_estimators", 100, 500),
        max_depth         = trial.suggest_int("max_depth", 3, 8),
        learning_rate     = trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        subsample         = trial.suggest_float("subsample", 0.6, 1.0),
        colsample_bytree  = trial.suggest_float("colsample_bytree", 0.6, 1.0),
        min_child_weight  = trial.suggest_int("min_child_weight", 1, 10),
        reg_alpha         = trial.suggest_float("reg_alpha", 1e-4, 1.0, log=True),
        reg_lambda        = trial.suggest_float("reg_lambda", 1e-4, 1.0, log=True),
        scale_pos_weight  = scale_pos,
        eval_metric       = "aucpr",
        use_label_encoder = False,
        random_state      = 42,
    )
    model = XGBClassifier(**params)
    cv = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
    scores = cross_val_score(model, X_train_t, y_train, cv=cv, scoring="average_precision")
    return scores.mean()

print("Running Optuna (40 trials)…")
study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=40, show_progress_bar=False)
best_params = study.best_params
best_params["scale_pos_weight"] = scale_pos
best_params["eval_metric"]      = "aucpr"
best_params["use_label_encoder"]= False
best_params["random_state"]     = 42
print(f"Best CV PR-AUC: {study.best_value:.4f}")

# ── 4. Final model + MLflow ───────────────────────────────────────
mlflow.set_experiment("fraud-detection")
with mlflow.start_run(run_name="xgb-optuna"):
    model = XGBClassifier(**best_params)
    model.fit(X_train_t, y_train,
              eval_set=[(X_test_t, y_test)],
              verbose=False)

    y_prob = model.predict_proba(X_test_t)[:, 1]
    y_pred = (y_prob >= 0.40).astype(int)

    auc    = roc_auc_score(y_test, y_prob)
    pr_auc = average_precision_score(y_test, y_prob)

    mlflow.log_params(best_params)
    mlflow.log_metrics({"roc_auc": auc, "pr_auc": pr_auc})
    print(f"\nTest  ROC-AUC : {auc:.4f}")
    print(f"Test  PR-AUC  : {pr_auc:.4f}")
    print(classification_report(y_test, y_pred, target_names=["legit", "fraud"]))

# ── 5. Save artefacts ─────────────────────────────────────────────
with open(MODELS_DIR / "model.pkl",        "wb") as f: pickle.dump(model, f)
with open(MODELS_DIR / "preprocessor.pkl", "wb") as f: pickle.dump(preprocessor, f)

metadata = {
    "feature_names": feature_names,
    "numeric_feats": NUMERIC_FEATS,
    "cat_feats":     CAT_FEATS,
    "threshold":     0.40,
    "roc_auc":       round(auc, 4),
    "pr_auc":        round(pr_auc, 4),
}
with open(MODELS_DIR / "metadata.json", "w") as f:
    json.dump(metadata, f, indent=2)

print("\nSaved: models/model.pkl  models/preprocessor.pkl  models/metadata.json")
