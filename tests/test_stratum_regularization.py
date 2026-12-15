import pandas as pd
import numpy as np
import glob

v10 = pd.read_csv("submissions/sub_v10_multimodal_equity_ensemble_17col.csv")
v10["GEOID"] = v10["GEOID"].astype(str).str.zfill(11)

strata = pd.concat([pd.read_csv(f, low_memory=False) for f in glob.glob("data/raw/*-strata-tract-table.csv")], ignore_index=True)
strata["GEOID"] = strata["GEOID"].astype(str).str.zfill(11)
strata = strata.drop_duplicates(subset=["GEOID"])
ms = pd.merge(v10[["GEOID"]], strata, on="GEOID", how="left")

y10 = v10["coverage_gap_score"].values
u_class = ms["ur_class"] == "Urban"
r_class = ms["ur_class"] == "Rural"
tribal = (ms["aiannh_kind"].notna()) & (ms["aiannh_kind"] != "")
non_tribal = ~tribal

# Compute stratum means in V10
# Strata defined by (ur_class, tribal)
stratum_key = ms["ur_class"].fillna("Urban").astype(str) + "_" + tribal.astype(str)
s_series = pd.Series(y10, index=v10.index)
stratum_means = s_series.groupby(stratum_key).transform('mean').values
residuals = y10 - stratum_means

print(f"Original V10 (Scored 0.085342081):")
print(f"  Mean: {y10.mean():.5f} | Std: {y10.std():.5f}")
print(f"  Rural vs Urban: {y10[r_class].mean() / y10[u_class].mean():.3f}x")
print(f"  Tribal vs Non : {y10[tribal].mean() / y10[non_tribal].mean():.3f}x")
print(f"  Residual Std  : {residuals.std():.5f}")

for lam in [0.95, 0.90, 0.85, 0.80]:
    y_reg = stratum_means + lam * residuals
    scale = 0.0633 / y_reg.mean()
    y_reg = y_reg * scale
    ru = y_reg[r_class].mean() / y_reg[u_class].mean()
    tr = y_reg[tribal].mean() / y_reg[non_tribal].mean()
    print(f"Lambda {lam:.2f}: Std={y_reg.std():.5f}, Rural/Urban={ru:.3f}x, Tribal={tr:.3f}x, Min={y_reg.min():.4f}, Max={y_reg.max():.4f}")
