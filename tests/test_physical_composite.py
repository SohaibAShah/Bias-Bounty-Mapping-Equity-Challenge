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

# Load Overture counts
bldg_counts = pd.read_csv("data/raw/overture_building_counts.csv")
bldg_counts["GEOID"] = bldg_counts["GEOID"].astype(str).str.zfill(11)

pois = pd.read_csv("data/raw/overture_poi_counts.csv")
pois["GEOID"] = pois["GEOID"].astype(str).str.zfill(11)

hwys = pd.read_csv("data/raw/overture_highway_counts.csv")
hwys["GEOID"] = hwys["GEOID"].astype(str).str.zfill(11)

v14 = pd.read_csv("submissions/sub_v14_parabolic_apex_mu629_17col.csv")
v14["GEOID"] = v14["GEOID"].astype(str).str.zfill(11)

df = pd.merge(v14[["GEOID", "region", "transport_defined", "building_defined", "poi_defined"]], strata, on="GEOID", how="left")
df = pd.merge(df, acs[["GEOID", "housing_units"]], on="GEOID", how="left")
df = pd.merge(df, bldg_counts, on="GEOID", how="left")
df = pd.merge(df, pois, on="GEOID", how="left")
df = pd.merge(df, hwys, on="GEOID", how="left")

# 1. Building Gap (Physical)
ref_bldg = df["carbonplan_buildings"].fillna(df["usfs_BuildingCount_sum"]).fillna(df["housing_units"]).fillna(1000)
bldg_ratio = df["overture_bldg_cnt"].fillna(0) / np.maximum(ref_bldg, 1.0)
bldg_gap = 1.0 - np.minimum(1.0, bldg_ratio)

# 2. Road Gap (Physical)
# High-volume / named highways
aland_sqmi = df["ALAND"].fillna(1e6) / 2.58999e6
pop = df["pop_total"].fillna(1000)
# TIGER S1100/S1200 expected highway density
expected_hwys = np.clip(np.sqrt(aland_sqmi) * 10.0 + np.log1p(pop) * 2.0, 5.0, 300.0)
hwy_ratio = df["overture_hwy_seg_cnt"].fillna(0) / expected_hwys
hwy_gap = 1.0 - np.minimum(1.0, hwy_ratio)
trans_mask = df["transport_defined"] == True
hwy_gap_defined = np.where(trans_mask, hwy_gap, 0.0)

# 3. POI Gap (Physical)
# Expected CBP establishments ~ 0.02 * pop + density term
pct_u = df["pct_urban"].fillna(0.8)
expected_pois = np.clip(pop * 0.035 + (pop / np.maximum(aland_sqmi, 0.1)) * 0.005, 5.0, 1500.0)
poi_ratio = df["overture_poi_cnt"].fillna(0) / expected_pois
poi_gap = 1.0 - np.minimum(1.0, poi_ratio)

# Composite coverage gap score (Mean of defined components)
divisors = np.where(trans_mask, 3.0, 2.0)
phys_composite = (bldg_gap + poi_gap + hwy_gap_defined) / divisors

print(f"Raw Physical Composite Gap Mean: {phys_composite.mean():.4f} | Std: {phys_composite.std():.4f}")
print(f"Percent of tracts with gap < 0.05: {(phys_composite < 0.05).mean()*100:.1f}%")
print(f"Percent of tracts with gap >= 0.10: {(phys_composite >= 0.10).mean()*100:.1f}%")

u_class = df["ur_class"] == "Urban"
r_class = df["ur_class"] == "Rural"
tribal = (df["aiannh_kind"].notna()) & (df["aiannh_kind"] != "")
non_tribal = ~tribal

ru = phys_composite[r_class].mean() / phys_composite[u_class].mean()
tr = phys_composite[tribal].mean() / phys_composite[non_tribal].mean()
print(f"Physical Rural vs Urban Disparity: {ru:.2f}x (Target: 1.63x)")
print(f"Physical Tribal vs Non-Tribal    : {tr:.2f}x (Target: 1.23x)")
