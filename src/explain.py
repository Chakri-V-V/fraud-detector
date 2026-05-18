"""
explain.py — SHAP explanations for the fraud model
Run: python src/explain.py
Outputs: reports/shap_summary.png  reports/shap_force_sample.png
"""
import json
import pickle
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

warnings.filterwarnings("ignore")

MODELS_DIR  = Path("models")
REPORTS_DIR = Path("reports")
REPORTS_DIR.mkdir(exist_ok=True)

# ── Load ──────────────────────────────────────────────────────────
with open(MODELS_DIR / "model.pkl",        "rb") as f: model = pickle.load(f)
with open(MODELS_DIR / "preprocessor.pkl", "rb") as f: prep  = pickle.load(f)
with open(MODELS_DIR / "metadata.json")         as f: meta  = json.load(f)

raw = pd.read_csv("data/claims.csv")

# Feature engineering (mirror train.py)
df = raw.copy()
df["attorney_no_police"]   = ((df["attorney_involved"]==1) & (df["police_report"]==0)).astype(int)
df["claim_per_policy_age"] = df["claim_amount"] / (df["policy_age_months"] + 1)
df["lag_x_attorney"]       = df["report_lag_days"] * df["attorney_involved"]
df["high_claim"]           = (df["claim_amount"] > df["claim_amount"].quantile(0.80)).astype(int)
df["claim_zscore"]         = (df["claim_amount"] - df["claim_amount"].mean()) / df["claim_amount"].std()

ALL_FEATS = meta["numeric_feats"] + meta["cat_feats"]
X = df[ALL_FEATS]
X_t = prep.transform(X)

feature_names = meta["feature_names"]

# ── SHAP values ───────────────────────────────────────────────────
explainer   = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_t)

# ── Plot 1: Summary (beeswarm) ────────────────────────────────────
plt.figure(figsize=(10, 7))
shap.summary_plot(shap_values, X_t, feature_names=feature_names,
                  show=False, plot_size=(10, 7))
plt.title("SHAP Feature Importance — Insurance Fraud Detector", fontsize=13, pad=12)
plt.tight_layout()
plt.savefig(REPORTS_DIR / "shap_summary.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: reports/shap_summary.png")

# ── Plot 2: Force plot for a high-risk claim ──────────────────────
fraud_idx = df[df["fraud_label"] == 1].index[0]
sv_single = shap_values[fraud_idx]
top_feats  = np.argsort(np.abs(sv_single))[-8:][::-1]

fig, ax = plt.subplots(figsize=(10, 4))
colors = ["#E94560" if v > 0 else "#27AE60" for v in sv_single[top_feats]]
bars = ax.barh([feature_names[i] for i in top_feats], sv_single[top_feats], color=colors)
ax.axvline(0, color="black", linewidth=0.8)
ax.set_xlabel("SHAP value (impact on fraud probability)")
ax.set_title(f"Single Prediction Explanation — Claim #{df.loc[fraud_idx,'claim_id']}", fontsize=12)
for bar, val in zip(bars, sv_single[top_feats]):
    ax.text(val + 0.002 * np.sign(val), bar.get_y() + bar.get_height()/2,
            f"{val:+.3f}", va="center", ha="left" if val >= 0 else "right", fontsize=9)
plt.tight_layout()
plt.savefig(REPORTS_DIR / "shap_force_sample.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: reports/shap_force_sample.png")
print("\nTop 5 features by mean |SHAP|:")
mean_abs = np.abs(shap_values).mean(axis=0)
for i in np.argsort(mean_abs)[::-1][:5]:
    print(f"  {feature_names[i]:<30} {mean_abs[i]:.4f}")
