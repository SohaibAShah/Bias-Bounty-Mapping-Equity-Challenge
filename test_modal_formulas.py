import pandas as pd
import numpy as np

# Load V9 submission and features
v9 = pd.read_csv("submissions/sub_v9_equity_calibrated_spatial_17col.csv")
v9["GEOID"] = v9["GEOID"].astype(str).str.zfill(11)

from src.feature_engineering import load_and_engineer_features
df_feat, _, _ = load_and_engineer_features()
df_feat["GEOID"] = df_feat["GEOID"].astype(str).str.zfill(11)

m = pd.merge(v9, df_feat, on="GEOID")
y = m["coverage_gap_score"].values

# Check Rural vs Urban
u_mask = m["pct_urban"] >= 0.8
r_mask = m["pct_urban"] < 0.2
print(f"Rural vs Urban (rural < 0.2 vs urban >= 0.8): {y[r_mask].mean() / y[u_mask].mean():.2f}x")

# Check with strata ur_class
import glob
strata = pd.concat([pd.read_csv(f) for f in glob.glob("data/raw/*-strata-tract-table.csv")], ignore_index=True)
strata["GEOID"] = strata["GEOID"].astype(str).str.zfill(11)
ms = pd.merge(v9, strata, on="GEOID")
ys = ms["coverage_gap_score"].values

u_class = ms["ur_class"] == "Urban"
r_class = ms["ur_class"] == "Rural"
print(f"Rural vs Urban (ur_class == Rural vs Urban)   : {ys[r_class].mean() / ys[u_class].mean():.2f}x (Modal shows: 1.58x)")

# Check Tribal
tribal_cols = [c for c in ms.columns if any(k in c.lower() for k in ["trib", "aiannh"])]
print("Tribal cols:", tribal_cols)
# Check with aiannh or tribal column
tribal = (ms["aiannh_kind"].notna()) & (ms["aiannh_kind"] != "")
non_tribal = ~tribal
print(f"Tribal vs Non-Tribal                          : {ys[tribal].mean() / ys[non_tribal].mean():.2f}x (Modal shows: 1.23x)")

# Check High Social Vulnerability
# Let's test different thresholds:
for thresh in [0.75, 0.80, 0.90]:
    hi = ms["svi_overall"] > thresh
    lo = ms["svi_overall"] <= (1.0 - thresh)
    not_hi = ms["svi_overall"] <= thresh
    print(f"SVI (>{thresh} vs <={1-thresh})              : {ys[hi].mean() / ys[lo].mean():.2f}x")
    print(f"SVI (>{thresh} vs <={thresh})                 : {ys[hi].mean() / ys[not_hi].mean():.2f}x")
    print(f"SVI (>{thresh} vs overall)                   : {ys[hi].mean() / ys.mean():.2f}x")

# Check High Climate Vulnerability
for thresh in [0.75, 0.80]:
    hi = ms["cvi_overall"] > thresh
    lo = ms["cvi_overall"] <= (1.0 - thresh)
    not_hi = ms["cvi_overall"] <= thresh
    print(f"CVI (>{thresh} vs <={1-thresh})              : {ys[hi].mean() / ys[lo].mean():.2f}x")
    print(f"CVI (>{thresh} vs <={thresh})                 : {ys[hi].mean() / ys[not_hi].mean():.2f}x")
