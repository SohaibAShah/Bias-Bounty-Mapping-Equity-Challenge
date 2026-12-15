import glob
import pandas as pd
import numpy as np

print("="*60)
print("INSPECTING EXTRACTED DATA")
print("="*60)

poi = pd.read_csv("data/raw/overture_poi_counts.csv")
hwy = pd.read_csv("data/raw/overture_highway_counts.csv")

poi["GEOID"] = poi["GEOID"].astype(str).str.split(".").str[0].str.zfill(11)
hwy["GEOID"] = hwy["GEOID"].astype(str).str.split(".").str[0].str.zfill(11)

print(f"POI tracts: {len(poi)}, total POIs: {poi['overture_poi_cnt'].sum():,}")
print(f"Highway tracts: {len(hwy)}, total Highway segments: {hwy['overture_hwy_seg_cnt'].sum():,}")

bldg_files = sorted(glob.glob("data/raw/overture_building_counts_*.csv"))
print(f"Completed building files ({len(bldg_files)}):")
for f in bldg_files:
    df = pd.read_csv(f)
    print(f"  {f}: {len(df)} tracts, total bldgs: {df['overture_bldg_cnt'].sum():,}, mean: {df['overture_bldg_cnt'].mean():.1f}")
