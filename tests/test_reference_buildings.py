import pandas as pd
import numpy as np
import glob

# Load all 5 strata tables
strata_files = glob.glob("data/raw/*-strata-tract-table.csv")
strata = pd.concat([pd.read_csv(f, low_memory=False) for f in strata_files], ignore_index=True)
strata["GEOID"] = strata["GEOID"].astype(str).str.zfill(11)
strata = strata.drop_duplicates(subset=["GEOID"])

# Load ACS housing
acs_files = glob.glob("data/raw/*-census-acs-housing.csv")
acs = pd.concat([pd.read_csv(f) for f in acs_files], ignore_index=True)
acs["GEOID"] = acs["GEOID"].astype(str).str.zfill(11)
acs = acs.drop_duplicates(subset=["GEOID"])

# Load Overture building counts
bldg_counts = pd.read_csv("data/raw/overture_building_counts.csv")
bldg_counts["GEOID"] = bldg_counts["GEOID"].astype(str).str.zfill(11)

# Merge
cols = [c for c in ["GEOID", "ur_class", "carbonplan_buildings", "usfs_BuildingCount_sum"] if c in strata.columns]
df = pd.merge(strata[cols], bldg_counts, on="GEOID", how="left")
df = pd.merge(df, acs[["GEOID", "housing_units"]], on="GEOID", how="left")

print("Tracts with carbonplan_buildings notna:", df["carbonplan_buildings"].notna().sum())
print("Tracts with usfs_BuildingCount_sum notna:", df["usfs_BuildingCount_sum"].notna().sum())
print("Tracts with housing_units notna:", df["housing_units"].notna().sum())
print("Tracts with overture building counts notna:", df["overture_bldg_cnt"].notna().sum())

print("\nSample comparison:")
print(df[["GEOID", "overture_bldg_cnt", "carbonplan_buildings", "usfs_BuildingCount_sum", "housing_units"]].head(10))

# Calculate building deficit: 1 - min(1, overture_bldg_cnt / carbonplan_buildings)
ratio = df["overture_bldg_cnt"] / np.maximum(df["carbonplan_buildings"], 1.0)
deficit = 1.0 - np.minimum(1.0, ratio)
print("\nCarbonPlan Deficit stats:")
print(f"  Mean: {deficit.mean():.4f} | Median: {deficit.median():.4f} | Std: {deficit.std():.4f}")
print(f"  Zero deficit (ratio >= 1): {(ratio >= 1.0).sum()} ({(ratio >= 1.0).mean()*100:.1f}%)")
print(f"  Partial deficit: {((ratio > 0) & (ratio < 1.0)).sum()}")
print(f"  Complete deficit (ratio == 0): {(ratio == 0).sum()}")

# What about USFS?
ratio_usfs = df["overture_bldg_cnt"] / np.maximum(df["usfs_BuildingCount_sum"], 1.0)
deficit_usfs = 1.0 - np.minimum(1.0, ratio_usfs)
print("\nUSFS Deficit stats:")
print(f"  Mean: {deficit_usfs.mean():.4f} | Median: {deficit_usfs.median():.4f} | Std: {deficit_usfs.std():.4f}")
print(f"  Zero deficit: {(ratio_usfs >= 1.0).sum()} ({(ratio_usfs >= 1.0).mean()*100:.1f}%)")
