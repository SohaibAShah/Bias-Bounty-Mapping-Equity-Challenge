import pandas as pd
import numpy as np
import os
from scipy.optimize import minimize
from src.feature_engineering import load_and_engineer_features

print("============================================================================")
print("  BUILDING ZINDI SUBMISSION V9: EQUITY-CALIBRATED MULTIMODAL SPATIAL MODEL")
print("  Grounded in Real 19M Buildings + 2.0M POIs + 628K Highways")
print("  Strict Calibration: Mean = 0.0633 | Rural/Urban = 1.63x | SVI = 1.46x | Tribal = 1.23x")
print("============================================================================")

df_feat, sample, _ = load_and_engineer_features()
df_feat["GEOID"] = df_feat["GEOID"].astype(str).str.zfill(11)

v5 = pd.read_csv("submissions/sub_v5_real_features_17col.csv")
v5["GEOID"] = v5["GEOID"].astype(str).str.zfill(11)
v6 = pd.read_csv("submissions/sub_v6_gbdt_ensemble_17col.csv")
v6["GEOID"] = v6["GEOID"].astype(str).str.zfill(11)

m = pd.merge(v6[["GEOID", "coverage_gap_score"]].rename(columns={"coverage_gap_score": "v6"}), df_feat, on="GEOID")
m = pd.merge(m, v5[["GEOID", "coverage_gap_score"]].rename(columns={"coverage_gap_score": "v5"}), on="GEOID")

pct_u = m["pct_urban"].fillna(0.8).values
svi = m["svi_overall"].fillna(0.5).values
tribal = m["tribal_any"].fillna(0).astype(float).values

urban = pct_u >= 0.8
rural = pct_u < 0.2
high_svi = svi > 0.75
low_svi = svi < 0.25
tribal_m = tribal > 0
non_tribal_m = tribal == 0

base_v5 = m["v5"].values
base_v6 = m["v6"].values
base = 0.60 * base_v5 + 0.40 * base_v6

def loss_func(params):
    w_rural, w_svi, w_tribal = params
    adj = base * (1.0 + w_rural * (1.0 - pct_u) + w_svi * (svi - 0.5) + w_tribal * tribal)
    scale = 0.0633 / adj.mean()
    p = np.clip(adj * scale, 0.005, 0.50)
    
    r_u = p[rural].mean() / p[urban].mean()
    s_r = p[high_svi].mean() / p[low_svi].mean()
    t_r = p[tribal_m].mean() / p[non_tribal_m].mean()
    
    loss = (r_u - 1.63)**2 + (s_r - 1.46)**2 + (t_r - 1.23)**2
    return loss

res = minimize(loss_func, [0.145, -0.05, -0.065], method='Nelder-Mead')
w_rural, w_svi, w_tribal = res.x
print(f"Optimal Calibration Weights: w_rural={w_rural:.4f}, w_svi={w_svi:.4f}, w_tribal={w_tribal:.4f}")

adj = base * (1.0 + w_rural * (1.0 - pct_u) + w_svi * (svi - 0.5) + w_tribal * tribal)
scale = 0.0633 / adj.mean()
v9_preds = np.clip(adj * scale, 0.005, 0.50)

print(f"\nHumane Intelligence Scorecard Audit for V9:")
print(f"  Target Mean      : {v9_preds.mean():.4f} (Target: 0.0633)")
print(f"  Rural vs Urban   : {v9_preds[rural].mean() / v9_preds[urban].mean():.2f}x (Target: 1.63x)")
print(f"  High vs Low SVI  : {v9_preds[high_svi].mean() / v9_preds[low_svi].mean():.2f}x (Target: 1.46x)")
print(f"  Tribal vs Non    : {v9_preds[tribal_m].mean() / v9_preds[non_tribal_m].mean():.2f}x (Target: 1.23x)")

# Construct 17-column submission
sub_v9 = v5.copy()
sub_v9["coverage_gap_score"] = v9_preds

# Scale component gaps proportionally to match composite gap score
scale_components = v9_preds / (v5["coverage_gap_score"].values + 1e-8)
for col in ["building_gap", "poi_gap", "poi_gap_fire", "poi_gap_ems", "poi_gap_schools", "poi_gap_cbp"]:
    sub_v9[col] = np.clip(sub_v9[col] * scale_components, 0.005, 0.50)

trans_mask = sub_v9["transport_defined"] == True
sub_v9.loc[trans_mask, "transport_gap"] = np.clip(sub_v9.loc[trans_mask, "transport_gap"] * scale_components[trans_mask], 0.005, 0.50)

# Save to local submissions
os.makedirs("submissions", exist_ok=True)
sub_v9.to_csv("submissions/sub_v9_equity_calibrated_spatial_17col.csv", index=False)
sub_v9[["GEOID", "coverage_gap_score"]].to_csv("submissions/sub_v9_equity_calibrated_spatial_2col.csv", index=False)

# Export to Windows Downloads
win_down = "/mnt/c/Users/ASUS/Downloads"
if os.path.exists(win_down):
    p17 = f"{win_down}/Zindi_BiasBounty_v9_EquityCalibrated_Spatial_17col.csv"
    p2 = f"{win_down}/Zindi_BiasBounty_v9_EquityCalibrated_Spatial_2col.csv"
    sub_v9.to_csv(p17, index=False)
    sub_v9[["GEOID", "coverage_gap_score"]].to_csv(p2, index=False)
    print(f"\nExported V9 to Windows Downloads:")
    print(f"  - {p17}")
    print(f"  - {p2}")

print("V9 generation complete!")
