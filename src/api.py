"""
api.py — FastAPI fraud detection endpoint
Run: uvicorn src.api:app --reload
"""
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODELS_DIR = Path("models")
with open(MODELS_DIR / "model.pkl",        "rb") as f: MODEL = pickle.load(f)
with open(MODELS_DIR / "preprocessor.pkl", "rb") as f: PREP  = pickle.load(f)
with open(MODELS_DIR / "metadata.json")         as f: META  = json.load(f)

EXPLAINER     = shap.TreeExplainer(MODEL)
FEATURE_NAMES = META["feature_names"]
THRESHOLD     = META["threshold"]

app = FastAPI(
    title="Insurance Fraud Detector",
    description="XGBoost + SHAP fraud risk scoring API",
    version="1.0.0",
)

class Claim(BaseModel):
    claim_id:          str   = Field(...,  example="CLM000001")
    policy_type:       str   = Field(...,  example="AUTO")
    incident_type:     str   = Field(...,  example="COLLISION")
    report_lag_days:   int   = Field(...,  ge=0,   example=45)
    claim_amount:      float = Field(...,  gt=0,   example=38400.0)
    attorney_involved: int   = Field(...,  ge=0, le=1, example=1)
    police_report:     int   = Field(...,  ge=0, le=1, example=0)
    num_witnesses:     int   = Field(...,  ge=0,   example=0)
    prior_claims:      int   = Field(...,  ge=0,   example=2)
    policy_age_months: int   = Field(...,  ge=1,   example=18)
    deductible:        int   = Field(...,  gt=0,   example=1000)

class Prediction(BaseModel):
    claim_id:          str
    fraud_probability: float
    fraud_flag:        bool
    risk_level:        str
    top_features:      dict
    threshold_used:    float

def _engineer(d: dict) -> pd.DataFrame:
    df = pd.DataFrame([d])
    df["attorney_no_police"]   = ((df["attorney_involved"]==1) & (df["police_report"]==0)).astype(int)
    df["claim_per_policy_age"] = df["claim_amount"] / (df["policy_age_months"] + 1)
    df["lag_x_attorney"]       = df["report_lag_days"] * df["attorney_involved"]
    df["high_claim"]           = (df["claim_amount"] > 36000).astype(int)
    df["claim_zscore"]         = (df["claim_amount"] - 18000) / 8000
    return df

@app.get("/health")
def health(): return {"status": "ok", "model": "xgboost-fraud-v1"}

@app.post("/predict", response_model=Prediction)
def predict(claim: Claim):
    try:
        row = _engineer(claim.model_dump())
        all_feats = META["numeric_feats"] + META["cat_feats"]
        X = row[all_feats]
        X_t = PREP.transform(X)

        prob = float(MODEL.predict_proba(X_t)[0, 1])
        flag = prob >= THRESHOLD
        risk = ("CRITICAL" if prob >= 0.80 else "HIGH" if prob >= 0.60
                else "MEDIUM" if prob >= 0.40 else "LOW")

        sv   = EXPLAINER.shap_values(X_t)[0]
        top5 = sorted(zip(FEATURE_NAMES, sv), key=lambda x: abs(x[1]), reverse=True)[:5]
        top5_dict = {k: round(float(v), 4) for k, v in top5}

        return Prediction(
            claim_id=claim.claim_id,
            fraud_probability=round(prob, 4),
            fraud_flag=flag,
            risk_level=risk,
            top_features=top5_dict,
            threshold_used=THRESHOLD,
        )
    except Exception as e:
        raise HTTPException(status_code=422, detail=str(e))
