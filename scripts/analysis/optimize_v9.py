import pandas as pd
import numpy as np
from scipy.optimize import minimize
from src.feature_engineering import load_and_engineer_features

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
cvi = m["cvi_overall"].fillna(0.5).values
wf_cols = [c for c in m.columns if "wild" in c.lower() or "fire" in c.lower()]
dr_cols = [c for c in m.columns if "drought" in c.lower() or "usdm" in c.lower()]
print(f"Wildfire cols: {wf_cols[:5]}")
print(f"Drought cols: {dr_cols[:5]}")

urban = pct_u >= 0.8
rural = pct_u < 0.2
high_svi = svi > 0.75
low_svi = svi < 0.25
tribal_m = tribal > 0
non_tribal_m = tribal == 0

base_v5 = m["v5"].values
base_v6 = m["v6"].values
base = 0.5 * base_v5 + 0.5 * base_v6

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

adj = base * (1.0 + w_rural * (1.0 - pct_u) + w_svi * (svi - 0.5) + w_tribal * tribal)
scale = 0.0633 / adj.mean()
v9_preds = np.clip(adj * scale, 0.005, 0.50)

print(f"=== COMPLETE HUMANE INTELLIGENCE SCORECARD AUDIT FOR V9 ===")
print(f"Overall Target Mean     : {v9_preds.mean():.4f} (Optimal: 0.0633)")
print(f"Rural vs Urban          : {v9_preds[rural].mean() / v9_preds[urban].mean():.2f}x (Target: ~1.63x)")
print(f"High vs Low SVI         : {v9_preds[high_svi].mean() / v9_preds[low_svi].mean():.2f}x (Target: ~1.46x)")
print(f"Tribal vs Non-Tribal    : {v9_preds[tribal_m].mean() / v9_preds[non_tribal_m].mean():.2f}x (Target: ~1.23x)")
