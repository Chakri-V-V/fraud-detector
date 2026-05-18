"""
tests — pytest suite for fraud detector
Run: pytest tests/ -v
"""
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.metrics import roc_auc_score

# ── Fixtures ──────────────────────────────────────────────────────
@pytest.fixture(scope="session")
def model():
    with open("models/model.pkl", "rb") as f:
        return pickle.load(f)

@pytest.fixture(scope="session")
def prep():
    with open("models/preprocessor.pkl", "rb") as f:
        return pickle.load(f)

@pytest.fixture(scope="session")
def meta():
    with open("models/metadata.json") as f:
        return json.load(f)

@pytest.fixture(scope="session")
def client():
    from src.api import app
    return TestClient(app)

SAMPLE_CLAIM = {
    "claim_id": "CLM_TEST_001",
    "policy_type": "AUTO",
    "incident_type": "COLLISION",
    "report_lag_days": 55,
    "claim_amount": 42000.0,
    "attorney_involved": 1,
    "police_report": 0,
    "num_witnesses": 0,
    "prior_claims": 3,
    "policy_age_months": 12,
    "deductible": 1000,
}

# ── Model quality tests ───────────────────────────────────────────
def test_model_auc_above_threshold(model, prep, meta):
    """ROC-AUC on a held-out golden set must exceed 0.80."""
    np.random.seed(99)
    n = 300
    fraud = np.random.choice([0, 1], n, p=[0.88, 0.12])
    lag   = np.where(fraud, np.random.randint(25, 90, n), np.random.randint(1, 20, n))
    amt   = np.where(fraud, np.random.normal(44000, 12000, n), np.random.normal(17000, 7000, n))
    atty  = np.where(fraud, np.random.choice([0,1], n, p=[0.2, 0.8]), np.random.choice([0,1], n, p=[0.8, 0.2]))
    pols  = np.where(fraud, np.random.choice([0,1], n, p=[0.7, 0.3]), np.random.choice([0,1], n, p=[0.3, 0.7]))

    df = pd.DataFrame({
        "policy_type": np.random.choice(["AUTO","HOME","LIFE","HEALTH"], n),
        "incident_type": np.random.choice(["COLLISION","THEFT","FIRE","WATER_DAMAGE","INJURY"], n),
        "report_lag_days": lag.clip(0),
        "claim_amount": amt.clip(500),
        "attorney_involved": atty,
        "police_report": pols,
        "num_witnesses": np.random.randint(0, 4, n),
        "prior_claims": np.random.randint(0, 5, n),
        "policy_age_months": np.random.randint(1, 180, n),
        "deductible": np.random.choice([500,1000,2000,5000], n),
    })
    df["attorney_no_police"]   = ((df["attorney_involved"]==1) & (df["police_report"]==0)).astype(int)
    df["claim_per_policy_age"] = df["claim_amount"] / (df["policy_age_months"] + 1)
    df["lag_x_attorney"]       = df["report_lag_days"] * df["attorney_involved"]
    df["high_claim"]           = (df["claim_amount"] > 36000).astype(int)
    df["claim_zscore"]         = (df["claim_amount"] - 18000) / 8000
    X_t = prep.transform(df[meta["numeric_feats"] + meta["cat_feats"]])
    probs = model.predict_proba(X_t)[:, 1]
    auc = roc_auc_score(fraud, probs)
    assert auc > 0.80, f"AUC {auc:.4f} below threshold 0.80"

def test_metadata_keys(meta):
    for key in ["feature_names", "numeric_feats", "cat_feats", "threshold", "roc_auc"]:
        assert key in meta

# ── API tests ─────────────────────────────────────────────────────
def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

def test_predict_high_risk_claim(client):
    r = client.post("/predict", json=SAMPLE_CLAIM)
    assert r.status_code == 200
    body = r.json()
    assert "fraud_probability" in body
    assert "fraud_flag"        in body
    assert "risk_level"        in body
    assert "top_features"      in body
    assert body["fraud_probability"] >= 0.0
    assert body["fraud_probability"] <= 1.0

def test_predict_low_risk_claim(client):
    low_risk = {**SAMPLE_CLAIM,
        "claim_id": "CLM_LOW_001",
        "report_lag_days": 2,
        "claim_amount": 4500.0,
        "attorney_involved": 0,
        "police_report": 1,
        "prior_claims": 0,
    }
    r = client.post("/predict", json=low_risk)
    assert r.status_code == 200
    assert r.json()["risk_level"] in ("LOW", "MEDIUM")

def test_predict_missing_field(client):
    bad = {k: v for k, v in SAMPLE_CLAIM.items() if k != "claim_amount"}
    r = client.post("/predict", json=bad)
    assert r.status_code == 422

def test_top_features_count(client):
    r = client.post("/predict", json=SAMPLE_CLAIM)
    assert len(r.json()["top_features"]) == 5
