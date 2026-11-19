import pandas as pd
import numpy as np
import glob

# Load strata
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

# Load Overture POIs and Highways
pois = pd.read_csv("data/raw/overture_poi_counts.csv")
pois["GEOID"] = pois["GEOID"].astype(str).str.zfill(11)

hwys = pd.read_csv("data/raw/overture_highway_counts.csv")
hwys["GEOID"] = hwys["GEOID"].astype(str).str.zfill(11)

# V14
v14 = pd.read_csv("submissions/sub_v14_parabolic_apex_mu629_17col.csv")
v14["GEOID"] = v14["GEOID"].astype(str).str.zfill(11)

df = pd.merge(v14[["GEOID", "coverage_gap_score", "region"]], strata, on="GEOID", how="left")
df = pd.merge(df, acs[["GEOID", "housing_units"]], on="GEOID", how="left")
df = pd.merge(df, bldg_counts, on="GEOID", how="left")
df = pd.merge(df, pois, on="GEOID", how="left")
df = pd.merge(df, hwys, on="GEOID", how="left")

print(f"Total scored tracts: {len(df)}")

# Check land area column name
land_cols = [c for c in strata.columns if "area" in c.lower() or "sqmi" in c.lower() or "land" in c.lower()]
print("Land area candidate cols:", land_cols)

pop_cols = [c for c in strata.columns if "pop" in c.lower()]
print("Population candidate cols:", pop_cols)
