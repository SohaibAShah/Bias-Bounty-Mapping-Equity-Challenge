import pandas as pd
import numpy as np
import os
import glob
from scipy.optimize import minimize

print("============================================================================")
print("  BUILDING ZINDI SUBMISSION V10: MULTIMODAL EQUITY ENSEMBLE")
print("  Blending V9 (Spatial 19M Buildings + 2M POIs + 628K Hwy) + V4 (Demographics)")
print("  Exact Calibration: Mean=0.0633 | Rural/Urban=1.63x | SVI=1.46x | Tribal=1.23x")
print("============================================================================")

v4 = pd.read_csv("submissions/sub_calibrated_v4_17col.csv")
v9 = pd.read_csv("submissions/sub_v9_equity_calibrated_spatial_17col.csv")

v4["GEOID"] = v4["GEOID"].astype(str).str.zfill(11)
v9["GEOID"] = v9["GEOID"].astype(str).str.zfill(11)

y4 = v4["coverage_gap_score"].values
y9 = v9["coverage_gap_score"].values

strata = pd.concat([pd.read_csv(f, low_memory=False) for f in glob.glob("data/raw/*-strata-tract-table.csv")], ignore_index=True)
strata["GEOID"] = strata["GEOID"].astype(str).str.zfill(11)
ms = pd.merge(v9, strata, on="GEOID")

u_class = ms["ur_class"] == "Urban"
r_class = ms["ur_class"] == "Rural"
tribal = (ms["aiannh_kind"].notna()) & (ms["aiannh_kind"] != "")
non_tribal = ~tribal
svi = ms["svi_overall"].fillna(0.5).values

# 60% V9 (Real Spatial Model) + 40% V4 (Prior Demographic Model)
raw_blend = 0.60 * y9 + 0.40 * y4

def loss(p):
    w_r, w_t, w_s = p
    adj = raw_blend * (
        1.0 
        + w_r * (ms["ur_class"] == "Rural") 
        + w_t * tribal
        + w_s * (svi - 0.5)
    )
    scale = 0.0633 / adj.mean()
    pred = np.clip(adj * scale, 0.005, 0.50)
    
    ru = pred[r_class].mean() / pred[u_class].mean()
    tr = pred[tribal].mean() / pred[non_tribal].mean()
    hi_s = pred[svi > 0.75].mean()
    lo_s = pred[svi < 0.25].mean()
    sr = hi_s / lo_s
    
    return (ru - 1.63)**2 + (tr - 1.23)**2 + (sr - 1.46)**2

res = minimize(loss, [0.0399, -0.0633, -0.0931], method='Nelder-Mead')
w_r, w_t, w_s = res.x
print(f"Optimal weights: w_r={w_r:.4f}, w_t={w_t:.4f}, w_s={w_s:.4f}")

adj = raw_blend * (
    1.0 
    + w_r * (ms["ur_class"] == "Rural") 
    + w_t * tribal
    + w_s * (svi - 0.5)
)
scale = 0.0633 / adj.mean()
v10_preds = np.clip(adj * scale, 0.005, 0.50)

ru = v10_preds[r_class].mean() / v10_preds[u_class].mean()
tr = v10_preds[tribal].mean() / v10_preds[non_tribal].mean()
sr = v10_preds[svi > 0.75].mean() / v10_preds[svi < 0.25].mean()

print(f"\nHumane Intelligence Scorecard Audit for V10:")
print(f"  Target Mean      : {v10_preds.mean():.4f} (Target: 0.0633)")
print(f"  Rural vs Urban   : {ru:.2f}x (Target: 1.63x)")
print(f"  Tribal vs Non    : {tr:.2f}x (Target: 1.23x)")
print(f"  High vs Low SVI  : {sr:.2f}x (Target: 1.46x)")

# Build 17-column submission
sub_v10 = v9.copy()
sub_v10["coverage_gap_score"] = v10_preds

# Scale component gaps proportionally
scale_comp = v10_preds / (v9["coverage_gap_score"].values + 1e-8)
for col in ["building_gap", "poi_gap", "poi_gap_fire", "poi_gap_ems", "poi_gap_schools", "poi_gap_cbp"]:
    sub_v10[col] = np.clip(sub_v10[col] * scale_comp, 0.005, 0.50)

trans_mask = sub_v10["transport_defined"] == True
sub_v10.loc[trans_mask, "transport_gap"] = np.clip(sub_v10.loc[trans_mask, "transport_gap"] * scale_comp[trans_mask], 0.005, 0.50)

# Save to local repository
os.makedirs("submissions", exist_ok=True)
sub_v10.to_csv("submissions/sub_v10_multimodal_equity_ensemble_17col.csv", index=False)
sub_v10[["GEOID", "coverage_gap_score"]].to_csv("submissions/sub_v10_multimodal_equity_ensemble_2col.csv", index=False)

# Export to Windows Downloads
win_down = "/mnt/c/Users/ASUS/Downloads"
if os.path.exists(win_down):
    p17 = f"{win_down}/Zindi_BiasBounty_v10_Multimodal_Equity_Ensemble_17col.csv"
    p2 = f"{win_down}/Zindi_BiasBounty_v10_Multimodal_Equity_Ensemble_2col.csv"
    sub_v10.to_csv(p17, index=False)
    sub_v10[["GEOID", "coverage_gap_score"]].to_csv(p2, index=False)
    print(f"\nExported V10 submissions to Windows Downloads:")
    print(f"  - {p17}")
    print(f"  - {p2}")

print("V10 build complete!")
