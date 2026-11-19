import pandas as pd
import numpy as np
import glob
from scipy.optimize import minimize

# Load V10
v10 = pd.read_csv("submissions/sub_v10_multimodal_equity_ensemble_17col.csv")
v10["GEOID"] = v10["GEOID"].astype(str).str.zfill(11)

# Load strata
strata = pd.concat([pd.read_csv(f, low_memory=False) for f in glob.glob("data/raw/*-strata-tract-table.csv")], ignore_index=True)
strata["GEOID"] = strata["GEOID"].astype(str).str.zfill(11)

m = pd.merge(v10, strata, on="GEOID")

y_v10 = m["coverage_gap_score"].values

# Groups
u_class = m["ur_class"] == "Urban"
r_class = m["ur_class"] == "Rural"
tribal = (m["aiannh_kind"].notna()) & (m["aiannh_kind"] != "")
non_tribal = ~tribal

svi = m["svi_overall"].fillna(0.5).values
cvi = m["cvi_overall"].fillna(0.5).values
# For Wildfire Hazard: check usfs or usgs columns
wf_cols = [c for c in m.columns if "wildfire" in c.lower() or "usfs" in c.lower()]
print("Wildfire candidate cols:", wf_cols[:10])

# Check how wildfire is defined in strata
wf_val = m["usgs_wildfire_burned_pct_area"].fillna(0).values if "usgs_wildfire_burned_pct_area" in m.columns else np.zeros(len(m))
if "usfs_WildfireHazardPotential_mean" in m.columns:
    wf_val = m["usfs_WildfireHazardPotential_mean"].fillna(0).values

print("Current V10 Ratios:")
print(f"  Rural vs Urban: {y_v10[r_class].mean() / y_v10[u_class].mean():.2f}x (Target: 1.63x)")
print(f"  Tribal vs Non : {y_v10[tribal].mean() / y_v10[non_tribal].mean():.2f}x (Target: 1.23x)")
