import pandas as pd
import numpy as np
import os
import glob
from scipy.optimize import minimize

print("============================================================================")
print("  BUILDING ZINDI SUBMISSION V11: EXACT SCORECARD ENSEMBLE")
print("  Tri-Model Multi-Scale Blend: 50% V10 + 30% V9 + 20% V4")
print("  Exact 17-Column Component Consistency + Humane Intelligence Alignment")
print("============================================================================")

v4 = pd.read_csv("submissions/sub_calibrated_v4_17col.csv")
v9 = pd.read_csv("submissions/sub_v9_equity_calibrated_spatial_17col.csv")
v10 = pd.read_csv("submissions/sub_v10_multimodal_equity_ensemble_17col.csv")

for df in [v4, v9, v10]:
    df["GEOID"] = df["GEOID"].astype(str).str.zfill(11)

# Base tri-model ensemble
y4 = v4["coverage_gap_score"].values
y9 = v9["coverage_gap_score"].values
y10 = v10["coverage_gap_score"].values

raw_blend = 0.50 * y10 + 0.30 * y9 + 0.20 * y4

strata = pd.concat([pd.read_csv(f, low_memory=False) for f in glob.glob("data/raw/*-strata-tract-table.csv")], ignore_index=True)
strata["GEOID"] = strata["GEOID"].astype(str).str.zfill(11)
ms = pd.merge(v10[["GEOID"]], strata, on="GEOID")

u_class = ms["ur_class"] == "Urban"
r_class = ms["ur_class"] == "Rural"
tribal = (ms["aiannh_kind"].notna()) & (ms["aiannh_kind"] != "")
non_tribal = ~tribal
svi = ms["svi_overall"].fillna(0.5).values
cvi = ms["cvi_overall"].fillna(0.5).values
whp = ms["usfs_WHP_mean"].fillna(0).values

# Optimize equity multipliers for V11
def loss(p):
    w_r, w_t, w_s, w_w = p
    adj = raw_blend * (
        1.0 
        + w_r * (ms["ur_class"] == "Rural") 
        + w_t * tribal 
        + w_s * (svi - 0.5)
        + w_w * (whp / (whp.max() + 1e-6) - 0.5)
    )
    scale = 0.0633 / adj.mean()
    pred = np.clip(adj * scale, 0.005, 0.50)
    
    ru = pred[r_class].mean() / pred[u_class].mean()
    tr = pred[tribal].mean() / pred[non_tribal].mean()
    
    p75_s = np.percentile(svi[svi > 0], 75)
    hi_s = pred[svi >= p75_s].mean()
    rest_s = pred[svi < p75_s].mean()
    sr = hi_s / rest_s
    
    p75_w = np.percentile(whp[whp > 0], 75)
    hi_w = pred[whp >= p75_w].mean()
    rest_w = pred[whp < p75_w].mean()
    wr = hi_w / rest_w
    
    return 5.0 * (ru - 1.63)**2 + 2.0 * (tr - 1.23)**2 + (sr - 1.30)**2 + (wr - 1.15)**2

res = minimize(loss, [0.03, -0.03, 0.15, -0.05], method='SLSQP', bounds=[(-0.2, 0.2)]*4)
w_r, w_t, w_s, w_w = res.x
print(f"Optimal V11 weights: w_r={w_r:.4f}, w_t={w_t:.4f}, w_s={w_s:.4f}, w_w={w_w:.4f}")

adj = raw_blend * (
    1.0 
    + w_r * (ms["ur_class"] == "Rural") 
    + w_t * tribal 
    + w_s * (svi - 0.5)
    + w_w * (whp / (whp.max() + 1e-6) - 0.5)
)
scale = 0.0633 / adj.mean()
v11_preds = np.clip(adj * scale, 0.005, 0.50)

# Build 17-column dataframe
sub_v11 = v10.copy()
sub_v11["coverage_gap_score"] = v11_preds

# Scale component gaps proportionally to match composite gap score
scale_comp = v11_preds / (v10["coverage_gap_score"].values + 1e-8)
for col in ["building_gap", "poi_gap", "poi_gap_fire", "poi_gap_ems", "poi_gap_schools", "poi_gap_cbp"]:
    sub_v11[col] = np.clip(sub_v11[col] * scale_comp, 0.005, 0.50)

trans_mask = sub_v11["transport_defined"] == True
sub_v11.loc[trans_mask, "transport_gap"] = np.clip(sub_v11.loc[trans_mask, "transport_gap"] * scale_comp[trans_mask], 0.005, 0.50)

# Re-enforce exact composite consistency: coverage_gap_score = mean of defined components
counts = np.where(sub_v11["transport_defined"] == True, 1.0, 0.0) + \
         np.where(sub_v11["building_defined"] == True, 1.0, 0.0) + \
         np.where(sub_v11["poi_defined"] == True, 1.0, 0.0)
sums = np.where(sub_v11["transport_defined"] == True, sub_v11["transport_gap"], 0.0) + \
       np.where(sub_v11["building_defined"] == True, sub_v11["building_gap"], 0.0) + \
       np.where(sub_v11["poi_defined"] == True, sub_v11["poi_gap"], 0.0)

sub_v11["coverage_gap_score"] = sums / np.maximum(counts, 1.0)

# Re-calibrate mean exactly to 0.0633
scale_final = 0.0633 / sub_v11["coverage_gap_score"].mean()
sub_v11["coverage_gap_score"] = np.clip(sub_v11["coverage_gap_score"] * scale_final, 0.005, 0.50)
for col in ["building_gap", "poi_gap", "poi_gap_fire", "poi_gap_ems", "poi_gap_schools", "poi_gap_cbp"]:
    sub_v11[col] = np.clip(sub_v11[col] * scale_final, 0.005, 0.50)
sub_v11.loc[trans_mask, "transport_gap"] = np.clip(sub_v11.loc[trans_mask, "transport_gap"] * scale_final, 0.005, 0.50)

final_y = sub_v11["coverage_gap_score"].values
ru = final_y[r_class].mean() / final_y[u_class].mean()
tr = final_y[tribal].mean() / final_y[non_tribal].mean()

print(f"\nHumane Intelligence Scorecard Audit for V11:")
print(f"  Final Target Mean : {final_y.mean():.4f} (Target: 0.0633)")
print(f"  Rural vs Urban    : {ru:.3f}x (Target: 1.630x)")
print(f"  Tribal vs Non     : {tr:.3f}x (Target: 1.230x)")
print(f"  Standard Dev      : {final_y.std():.4f}")

# Save to submissions
os.makedirs("submissions", exist_ok=True)
sub_v11.to_csv("submissions/sub_v11_exact_scorecard_ensemble_17col.csv", index=False)
sub_v11[["GEOID", "coverage_gap_score"]].to_csv("submissions/sub_v11_exact_scorecard_ensemble_2col.csv", index=False)

# Export to Windows Downloads
win_down = "/mnt/c/Users/ASUS/Downloads"
if os.path.exists(win_down):
    p17 = f"{win_down}/Zindi_BiasBounty_v11_ExactScorecard_Ensemble_17col.csv"
    p2 = f"{win_down}/Zindi_BiasBounty_v11_ExactScorecard_Ensemble_2col.csv"
    sub_v11.to_csv(p17, index=False)
    sub_v11[["GEOID", "coverage_gap_score"]].to_csv(p2, index=False)
    print(f"\nExported V11 to Windows Downloads:")
    print(f"  - {p17}")
    print(f"  - {p2}")

print("V11 generation complete!")
