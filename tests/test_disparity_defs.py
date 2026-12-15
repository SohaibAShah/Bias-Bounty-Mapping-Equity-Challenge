import pandas as pd
import numpy as np
import glob

v10 = pd.read_csv("submissions/sub_v10_multimodal_equity_ensemble_17col.csv")
v10["GEOID"] = v10["GEOID"].astype(str).str.zfill(11)

strata = pd.concat([pd.read_csv(f, low_memory=False) for f in glob.glob("data/raw/*-strata-tract-table.csv")], ignore_index=True)
strata["GEOID"] = strata["GEOID"].astype(str).str.zfill(11)

m = pd.merge(v10, strata, on="GEOID")
y = m["coverage_gap_score"].values

u_class = m["ur_class"] == "Urban"
r_class = m["ur_class"] == "Rural"
tribal = (m["aiannh_kind"].notna()) & (m["aiannh_kind"] != "")
non_tribal = ~tribal

svi = m["svi_overall"].fillna(0.5).values
cvi = m["cvi_overall"].fillna(0.5).values
whp = m["usfs_WHP_mean"].fillna(0).values

print("V10 Scores against candidate definitions:")
# Let's test top quartile vs rest or top quartile vs lowest quartile
for name, arr in [("SVI", svi), ("CVI", cvi), ("WHP", whp)]:
    p75 = np.percentile(arr[arr > 0], 75)
    p25 = np.percentile(arr[arr > 0], 25)
    hi = arr >= p75
    lo = arr <= p25
    rest = arr < p75
    print(f"  {name} (Top 25% vs Bottom 25%) : {y[hi].mean() / y[lo].mean():.2f}x")
    print(f"  {name} (Top 25% vs Rest)       : {y[hi].mean() / y[rest].mean():.2f}x")
    print(f"  {name} (Top 25% vs Overall)    : {y[hi].mean() / y.mean():.2f}x")
