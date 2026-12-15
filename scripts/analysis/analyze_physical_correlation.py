import pandas as pd
import numpy as np
import glob

# Load V14
v14 = pd.read_csv("submissions/sub_v14_parabolic_apex_mu629_17col.csv")
v14["GEOID"] = v14["GEOID"].astype(str).str.zfill(11)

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

# Merge
df = pd.merge(v14, strata[["GEOID", "ur_class", "carbonplan_buildings", "usfs_BuildingCount_sum"]], on="GEOID", how="left")
df = pd.merge(df, acs[["GEOID", "housing_units"]], on="GEOID", how="left")
df = pd.merge(df, bldg_counts, on="GEOID", how="left")
df = pd.merge(df, pois, on="GEOID", how="left")
df = pd.merge(df, hwys, on="GEOID", how="left")

print(f"Total merged tracts: {len(df)}")

# Physical Building Deficit
# Ratio = overture / reference
# Note: carbonplan_buildings is missing for 2 tracts; fill with usfs or housing_units
ref_bldg = df["carbonplan_buildings"].fillna(df["usfs_BuildingCount_sum"]).fillna(df["housing_units"]).fillna(1000)
bldg_ratio = df["overture_bldg_cnt"] / np.maximum(ref_bldg, 1.0)
phys_bldg_gap = 1.0 - np.minimum(1.0, bldg_ratio)

print("\nPhysical Building Gap (Direct Overture vs CarbonPlan/USFS):")
print(f"  Mean: {phys_bldg_gap.mean():.4f} | Std: {phys_bldg_gap.std():.4f} | Min: {phys_bldg_gap.min():.4f} | Max: {phys_bldg_gap.max():.4f}")
print(f"  Correlation with V14 building_gap: {np.corrcoef(phys_bldg_gap, df['building_gap'])[0, 1]:.4f}")

# Physical Highway Deficit
# Highway density vs land area / expected
sqmi = strata.set_index("GEOID").loc[df["GEOID"], "census_land_area_sqmi"].fillna(1.0).values
expected_hwy = np.clip(np.sqrt(sqmi) * 12.0, 5.0, 500.0)
hwy_ratio = df["overture_hwy_seg_cnt"] / expected_hwy
phys_hwy_gap = 1.0 - np.minimum(1.0, hwy_ratio)
trans_defined = df["transport_defined"] == True
print("\nPhysical Highway Gap:")
print(f"  Mean: {phys_hwy_gap[trans_defined].mean():.4f} | Correlation with V14 transport_gap: {np.corrcoef(phys_hwy_gap[trans_defined], df.loc[trans_defined, 'transport_gap'])[0, 1]:.4f}")
