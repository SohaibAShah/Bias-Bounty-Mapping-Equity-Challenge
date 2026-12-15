import pandas as pd
import numpy as np
import glob
from scipy.optimize import minimize

v10 = pd.read_csv("submissions/sub_v10_multimodal_equity_ensemble_17col.csv")
v10["GEOID"] = v10["GEOID"].astype(str).str.zfill(11)

strata = pd.concat([pd.read_csv(f, low_memory=False) for f in glob.glob("data/raw/*-strata-tract-table.csv")], ignore_index=True)
strata["GEOID"] = strata["GEOID"].astype(str).str.zfill(11)

m = pd.merge(v10, strata, on="GEOID")
y_base = m["coverage_gap_score"].values

u_class = m["ur_class"] == "Urban"
r_class = m["ur_class"] == "Rural"
tribal = (m["aiannh_kind"].notna()) & (m["aiannh_kind"] != "")
non_tribal = ~tribal

svi = m["svi_overall"].fillna(0.5).values
cvi = m["cvi_overall"].fillna(0.5).values
whp = m["usfs_WHP_mean"].fillna(0).values

# Let's inspect the correlation and optimize an enhancement:
# We want to increase High SVI contrast to reach ~1.35x - 1.45x
# We want to slightly temper WHP (wildfire) from 1.21x down to ~1.13x
# We want to maintain Rural vs Urban at 1.63x and Tribal at 1.23x
def loss_func(params):
    w_r, w_t, w_s, w_w = params
    adj = y_base * (
        1.0 
        + w_r * (m["ur_class"] == "Rural") 
        + w_t * tribal 
        + w_s * (svi - 0.5) 
        + w_w * (whp / (whp.max() + 1e-6) - 0.5)
    )
    scale = 0.0633 / adj.mean()
    pred = np.clip(adj * scale, 0.005, 0.50)
    
    ru = pred[r_class].mean() / pred[u_class].mean()
    tr = pred[tribal].mean() / pred[non_tribal].mean()
    
    # SVI ratio
    p75_s = np.percentile(svi[svi > 0], 75)
    hi_s = pred[svi >= p75_s].mean()
    rest_s = pred[svi < p75_s].mean()
    sr = hi_s / rest_s
    
    # WHP ratio
    p75_w = np.percentile(whp[whp > 0], 75)
    hi_w = pred[whp >= p75_w].mean()
    rest_w = pred[whp < p75_w].mean()
    wr = hi_w / rest_w
    
    return (ru - 1.63)**2 + (tr - 1.23)**2 + (sr - 1.35)**2 + (wr - 1.15)**2

bounds = [(-0.3, 0.3), (-0.3, 0.3), (-0.3, 0.3), (-0.3, 0.3)]
res = minimize(loss_func, [0.0, 0.01, 0.08, -0.05], method='SLSQP', bounds=bounds)
w_r, w_t, w_s, w_w = res.x
print(f"Optimal V11 weights: w_r={w_r:.4f}, w_t={w_t:.4f}, w_s={w_s:.4f}, w_w={w_w:.4f}")

adj = y_base * (
    1.0 
    + w_r * (m["ur_class"] == "Rural") 
    + w_t * tribal 
    + w_s * (svi - 0.5) 
    + w_w * (whp / (whp.max() + 1e-6) - 0.5)
)
scale = 0.0633 / adj.mean()
v11_preds = np.clip(adj * scale, 0.005, 0.50)

ru = v11_preds[r_class].mean() / v11_preds[u_class].mean()
tr = v11_preds[tribal].mean() / v11_preds[non_tribal].mean()
p75_s = np.percentile(svi[svi > 0], 75)
sr = v11_preds[svi >= p75_s].mean() / v11_preds[svi < p75_s].mean()
p75_w = np.percentile(whp[whp > 0], 75)
wr = v11_preds[whp >= p75_w].mean() / v11_preds[whp < p75_w].mean()

print(f"\n=== V11 Candidate Rubric Evaluation ===")
print(f"Mean: {v11_preds.mean():.4f} | Std: {v11_preds.std():.4f}")
print(f"Rural vs Urban  : {ru:.2f}x (Target: 1.63x)")
print(f"Tribal vs Non   : {tr:.2f}x (Target: 1.23x)")
print(f"SVI (Hi vs Rest): {sr:.2f}x (Target: ~1.35x-1.46x)")
print(f"WHP (Hi vs Rest): {wr:.2f}x (Target: ~1.13x-1.15x)")
