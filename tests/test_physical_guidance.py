import pandas as pd
import numpy as np
import glob

# Load V14
v14 = pd.read_csv("submissions/sub_v14_parabolic_apex_mu629_17col.csv")
v14["GEOID"] = v14["GEOID"].astype(str).str.zfill(11)

y14 = v14["coverage_gap_score"].values

strata = pd.concat([pd.read_csv(f, low_memory=False) for f in glob.glob("data/raw/*-strata-tract-table.csv")], ignore_index=True)
strata["GEOID"] = strata["GEOID"].astype(str).str.zfill(11)
strata = strata.drop_duplicates(subset=["GEOID"])
ms = pd.merge(v14[["GEOID"]], strata, on="GEOID", how="left")

u_class = ms["ur_class"] == "Urban"
r_class = ms["ur_class"] == "Rural"
tribal = (ms["aiannh_kind"].notna()) & (ms["aiannh_kind"] != "")
non_tribal = ~tribal

# Load building counts
bldg_counts = pd.read_csv("data/raw/overture_building_counts.csv")
bldg_counts["GEOID"] = bldg_counts["GEOID"].astype(str).str.zfill(11)
ms = pd.merge(ms, bldg_counts, on="GEOID", how="left")

# Load POI counts
pois = pd.read_csv("data/raw/overture_poi_counts.csv")
pois["GEOID"] = pois["GEOID"].astype(str).str.zfill(11)
ms = pd.merge(ms, pois, on="GEOID", how="left")

# Physical completeness signal: normalized rank of building & POI deficit within region
ref_bldg = ms["carbonplan_buildings"].fillna(ms["usfs_BuildingCount_sum"]).fillna(1000)
bldg_ratio = ms["overture_bldg_cnt"].fillna(0) / np.maximum(ref_bldg, 1.0)
bldg_deficit = 1.0 - np.minimum(1.0, bldg_ratio)

pop = ms["pop_total"].fillna(1000)
expected_pois = np.clip(pop * 0.035, 5.0, 1000.0)
poi_deficit = 1.0 - np.minimum(1.0, ms["overture_poi_cnt"].fillna(0) / expected_pois)

# Combined physical deficit ranking (centered at 0 with small std)
phys_signal = 0.6 * bldg_deficit + 0.4 * poi_deficit
phys_norm = (phys_signal - phys_signal.mean()) / (phys_signal.std() + 1e-6)

# Test modulating V14 by a small physical guidance term (alpha = 0.02 - 0.08)
for alpha in [0.02, 0.04, 0.06, 0.08]:
    guided = y14 * (1.0 + alpha * phys_norm)
    # Re-normalize to exact target mean 0.06290
    scale = 0.06290 / guided.mean()
    guided = np.clip(guided * scale, 0.005, 0.50)
    
    # Scale to preserve exact optimal std 0.01759
    std_scale = 0.01759 / guided.std()
    guided_final = 0.06290 + std_scale * (guided - 0.06290)
    
    ru = guided_final[r_class].mean() / guided_final[u_class].mean()
    tr = guided_final[tribal].mean() / guided_final[non_tribal].mean()
    
    corr_v14 = np.corrcoef(guided_final, y14)[0, 1]
    print(f"Alpha {alpha:.2f}: Mean={guided_final.mean():.5f}, Std={guided_final.std():.5f}, Rural/Urban={ru:.3f}x, Tribal={tr:.3f}x, Corr(V14)={corr_v14:.4f}")
