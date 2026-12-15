import pandas as pd
import numpy as np

pois = pd.read_csv("data/raw/overture_poi_counts.csv")
pois["GEOID"] = pois["GEOID"].astype(str).str.zfill(11)

hwys = pd.read_csv("data/raw/overture_highway_counts.csv")
hwys["GEOID"] = hwys["GEOID"].astype(str).str.zfill(11)

print("POIs columns:", list(pois.columns))
print(pois.head(5))

print("\nHwys columns:", list(hwys.columns))
print(hwys.head(5))
