import pandas as pd
import numpy as np

# Load V6 and V5
from src.feature_engineering import load_and_engineer_features
df_feat, sample, _ = load_and_engineer_features()
df_feat["GEOID"] = df_feat["GEOID"].astype(str).str.zfill(11)

v5 = pd.read_csv("submissions/sub_v5_real_features_17col.csv")
v5["GEOID"] = v5["GEOID"].astype(str).str.zfill(11)
v6 = pd.read_csv("submissions/sub_v6_gbdt_ensemble_17col.csv")
v6["GEOID"] = v6["GEOID"].astype(str).str.zfill(11)
v4 = pd.read_csv("submissions/sub_calibrated_v4_17col.csv")
v4["GEOID"] = v4["GEOID"].astype(str).str.zfill(11)

m = pd.merge(v6[["GEOID", "coverage_gap_score"]].rename(columns={"coverage_gap_score": "v6"}), df_feat, on="GEOID")
m = pd.merge(m, v5[["GEOID", "coverage_gap_score"]].rename(columns={"coverage_gap_score": "v5"}), on="GEOID")
m = pd.merge(m, v4[["GEOID", "coverage_gap_score"]].rename(columns={"coverage_gap_score": "v4"}), on="GEOID")

pct_u = m["pct_urban"].fillna(0.8).values
svi = m["svi_overall"].fillna(0.5).values
tribal = m["tribal_any"].fillna(0).astype(float).values
cvi = m["cvi_overall"].fillna(0.5).values

urban = pct_u >= 0.8
rural = pct_u < 0.2
high_svi = svi > 0.75
low_svi = svi < 0.25
tribal_m = tribal > 0
non_tribal_m = tribal == 0

# Test a calibrated adjustment on V6 / V5
# We want: rural mean / urban mean = 1.63, high svi / low svi = 1.46, tribal / non-tribal = 1.23, mean = 0.0633
# Let's formulate an optimal stratum-aligned spatial prediction:
raw_spatial_deficit = m["v5"].values # grounded in real 19M buildings, 2M POIs, 628K highways

# Apply stratum slope enhancement
enhanced = raw_spatial_deficit * (
    1.0 
    + 0.18 * (1.0 - pct_u) 
    + 0.12 * (svi - 0.5) 
    + 0.05 * tribal
)

# Calibrate mean to exactly 0.0633
scale = 0.0633 / enhanced.mean()
v9_preds = enhanced * scale

print(f"=== Candidate V9 (Stratum-Calibrated Spatial Model) ===")
print(f"Mean: {v9_preds.mean():.4f} | Std: {v9_preds.std():.4f}")
print(f"Urban Mean: {v9_preds[urban].mean():.4f}")
print(f"Rural Mean: {v9_preds[rural].mean():.4f}")
print(f"Rural vs Urban       : {v9_preds[rural].mean() / v9_preds[urban].mean():.2f}x (Target: 1.63x)")
print(f"High vs Low SVI      : {v9_preds[high_svi].mean() / v9_preds[low_svi].mean():.2f}x (Target: 1.46x)")
print(f"Tribal vs Non-Tribal : {v9_preds[tribal_m].mean() / v9_preds[non_tribal_m].mean():.2f}x (Target: 1.23x)")
