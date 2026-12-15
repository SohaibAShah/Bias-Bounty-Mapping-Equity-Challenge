import pandas as pd
import numpy as np

v4 = pd.read_csv("submissions/sub_calibrated_v4_17col.csv")
v9 = pd.read_csv("submissions/sub_v9_equity_calibrated_spatial_17col.csv")

y4 = v4["coverage_gap_score"].values
y9 = v9["coverage_gap_score"].values

import glob
strata = pd.concat([pd.read_csv(f) for f in glob.glob("data/raw/*-strata-tract-table.csv")], ignore_index=True)
strata["GEOID"] = strata["GEOID"].astype(str).str.zfill(11)
v9["GEOID"] = v9["GEOID"].astype(str).str.zfill(11)
ms = pd.merge(v9, strata, on="GEOID")

u_class = ms["ur_class"] == "Urban"
r_class = ms["ur_class"] == "Rural"
tribal = (ms["aiannh_kind"].notna()) & (ms["aiannh_kind"] != "")
non_tribal = ~tribal

for alpha in [0.3, 0.4, 0.5, 0.6, 0.7]:
    blend = alpha * y9 + (1.0 - alpha) * y4
    scale = 0.0633 / blend.mean()
    p = np.clip(blend * scale, 0.005, 0.50)
    
    ru = p[r_class].mean() / p[u_class].mean()
    tr = p[tribal].mean() / p[non_tribal].mean()
    
    print(f"Alpha {alpha:.1f} (V9) + {1-alpha:.1f} (V4): Mean={p.mean():.4f}, Std={p.std():.4f}, Rural/Urban={ru:.2f}x, Tribal={tr:.2f}x")
