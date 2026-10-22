import pandas as pd
import numpy as np

sub = pd.read_csv("submissions/sub_v10_multimodal_equity_ensemble_17col.csv")
print("=== Component Summary in V10 ===")
for col in ["coverage_gap_score", "transport_gap", "building_gap", "poi_gap", "poi_gap_fire", "poi_gap_ems", "poi_gap_schools", "poi_gap_cbp"]:
    vals = sub[col].values
    print(f"{col:20s}: Mean={vals.mean():.4f}, Std={vals.std():.4f}, Min={vals.min():.4f}, Max={vals.max():.4f}")

print("\n=== Defined Flags Count ===")
for flag in ["transport_defined", "building_defined", "poi_defined", "poi_defined_fire", "poi_defined_ems", "poi_defined_schools", "poi_defined_cbp"]:
    print(f"{flag:22s}: True={sub[flag].sum()}, False={(~sub[flag]).sum()}")
