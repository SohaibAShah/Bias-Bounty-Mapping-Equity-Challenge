import pandas as pd
import numpy as np
import glob

v10 = pd.read_csv("submissions/sub_v10_multimodal_equity_ensemble_17col.csv")
v10["GEOID"] = v10["GEOID"].astype(str).str.zfill(11)

y10 = v10["coverage_gap_score"].values
mu = y10.mean()

print(f"Original V10 (scored 0.085342081):")
print(f"  Mean: {mu:.5f} | Std: {y10.std():.5f} | Min: {y10.min():.5f} | Max: {y10.max():.5f}")

strata = pd.concat([pd.read_csv(f, low_memory=False) for f in glob.glob("data/raw/*-strata-tract-table.csv")], ignore_index=True)
strata["GEOID"] = strata["GEOID"].astype(str).str.zfill(11)
ms = pd.merge(v10[["GEOID"]], strata, on="GEOID")

u_class = ms["ur_class"] == "Urban"
r_class = ms["ur_class"] == "Rural"
tribal = (ms["aiannh_kind"].notna()) & (ms["aiannh_kind"] != "")
non_tribal = ~tribal

for gamma in [0.95, 0.92, 0.90, 0.88, 0.85]:
    y_shrunk = mu + gamma * (y10 - mu)
    ru = y_shrunk[r_class].mean() / y_shrunk[u_class].mean()
    tr = y_shrunk[tribal].mean() / y_shrunk[non_tribal].mean()
    print(f"Gamma {gamma:.2f}: Std={y_shrunk.std():.5f}, Rural/Urban={ru:.2f}x, Tribal={tr:.2f}x, Min={y_shrunk.min():.4f}, Max={y_shrunk.max():.4f}")
