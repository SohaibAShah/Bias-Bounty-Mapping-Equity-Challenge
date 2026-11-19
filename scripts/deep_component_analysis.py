import pandas as pd
import numpy as np
import glob

# Load structural data
st = pd.concat([pd.read_parquet(f) for f in glob.glob("data/processed/structural/*.parquet") if "discovery" not in f and "pred" not in f], ignore_index=True)
st["GEOID"] = st["GEOID"].astype(str).str.zfill(11)

# Load strata
strata = pd.concat([pd.read_csv(f, low_memory=False) for f in glob.glob("data/raw/*-strata-tract-table.csv")], ignore_index=True)
strata["GEOID"] = strata["GEOID"].astype(str).str.zfill(11)
strata = strata.drop_duplicates(subset=["GEOID"])

# Load ACS
acs = pd.concat([pd.read_csv(f) for f in glob.glob("data/raw/*-census-acs-housing.csv")], ignore_index=True)
acs["GEOID"] = acs["GEOID"].astype(str).str.zfill(11)
acs = acs.drop_duplicates(subset=["GEOID"])

# Load sample
sample = pd.read_csv("data/raw/SampleSubmission.csv")
sample["GEOID"] = sample["GEOID"].astype(str).str.zfill(11)

# Merge
df = sample[["GEOID"]].merge(st, on="GEOID", how="left").merge(strata, on="GEOID", how="left").merge(acs[["GEOID", "housing_units"]], on="GEOID", how="left")

print(f"Total merged tracts: {len(df)}")
print("Transport highway km stats:")
print(df["road_km_hwy"].describe())
print(f"Tracts with road_km_hwy > 0: {(df['road_km_hwy'] > 0).sum()} ({(df['road_km_hwy'] > 0).mean()*100:.1f}%)")
print(f"Tracts with motor/trunk/primary > 0: {((df['road_km_motorway'] + df['road_km_trunk'] + df['road_km_primary']) > 0).sum()}")

print("\nBuilding comparisons:")
bldg_ref = df["carbonplan_buildings"].fillna(df["usfs_BuildingCount_sum"]).fillna(df["housing_units_y"])
ratio_bldg = df["bldg_total"] / np.maximum(bldg_ref, 1.0)
print("bldg_total / bldg_ref ratio stats:")
print(ratio_bldg.describe())

print("\nPOI comparisons:")
print(df[["poi_total", "poi_fire", "poi_ems", "poi_schools"]].describe())
