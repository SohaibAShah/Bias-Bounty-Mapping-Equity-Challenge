import pandas as pd
import numpy as np

sub = pd.read_csv("submissions/sub_v19_dual_anchor_s3_17col.csv")
sub["GEOID"] = sub["GEOID"].astype(str).str.zfill(11)

print("V19 Summary by Region:")
agg = sub.groupby("region")["coverage_gap_score"].agg(["count", "mean", "std", "min", "max"])
print(agg)

# Check disparity ratios per region
sample = pd.read_csv("data/raw/SampleSubmission.csv")
sample["GEOID"] = sample["GEOID"].astype(str).str.zfill(11)

import glob
strata = pd.concat([pd.read_csv(f, dtype={"GEOID": str}, low_memory=False)
                    for f in glob.glob("data/raw/*-strata-tract-table.csv")]).drop_duplicates("GEOID")
m = sub.merge(strata, on="GEOID", how="left")

for reg, grp in m.groupby("region"):
    y = grp["coverage_gap_score"].values
    ru = y[grp["ur_class"] == "Rural"].mean() / y[grp["ur_class"] == "Urban"].mean() if (grp["ur_class"] == "Rural").sum() > 0 else np.nan
    tr = y[grp["tribal_any"].astype(str).str.lower() == "true"].mean() / y[grp["tribal_any"].astype(str).str.lower() == "false"].mean() if (grp["tribal_any"].astype(str).str.lower() == "true").sum() > 0 else np.nan
    print(f"Region {reg:18s} | Count: {len(grp):4d} | Mean: {y.mean():.4f} | Std: {y.std():.4f} | Rural: {ru:.2f}x | Tribal: {tr:.2f}x")
