"""
generate_data.py
Generates synthetic insurance claims dataset — 5000 records, ~12% fraud rate.
Run: python data/generate_data.py
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
N = 5000
FRAUD_RATE = 0.12

fraud = rng.choice([0, 1], size=N, p=[1 - FRAUD_RATE, FRAUD_RATE])

policy_types   = rng.choice(["AUTO", "HOME", "LIFE", "HEALTH"], size=N, p=[0.45, 0.30, 0.15, 0.10])
incident_types = rng.choice(["COLLISION", "THEFT", "FIRE", "WATER_DAMAGE", "INJURY"], size=N)

# Fraud claims tend to: report late, involve attorneys, skip police reports, claim more
report_lag = np.where(fraud, rng.integers(20, 90, N), rng.integers(1, 20, N))
claim_amt  = np.where(fraud,
    rng.normal(45000, 15000, N).clip(5000, 150000),
    rng.normal(18000, 8000,  N).clip(500,  80000))
attorney   = np.where(fraud, rng.choice([0,1], N, p=[0.2, 0.8]), rng.choice([0,1], N, p=[0.8, 0.2]))
police_rpt = np.where(fraud, rng.choice([0,1], N, p=[0.7, 0.3]), rng.choice([0,1], N, p=[0.3, 0.7]))
witnesses  = np.where(fraud, rng.integers(0, 2, N), rng.integers(0, 4, N))
prior_claims = rng.integers(0, 6, N)
policy_age = rng.integers(1, 180, N)  # months
deductible = rng.choice([500, 1000, 2000, 5000], N)

df = pd.DataFrame({
    "claim_id":          [f"CLM{i:06d}" for i in range(N)],
    "policy_type":       policy_types,
    "incident_type":     incident_types,
    "report_lag_days":   report_lag.astype(int),
    "claim_amount":      claim_amt.round(2),
    "attorney_involved": attorney.astype(int),
    "police_report":     police_rpt.astype(int),
    "num_witnesses":     witnesses.astype(int),
    "prior_claims":      prior_claims.astype(int),
    "policy_age_months": policy_age.astype(int),
    "deductible":        deductible.astype(int),
    "fraud_label":       fraud.astype(int),
})

df.to_csv("data/claims.csv", index=False)
print(f"Saved {N} records. Fraud rate: {fraud.mean():.1%}")
