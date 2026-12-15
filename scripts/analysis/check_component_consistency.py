import pandas as pd
import numpy as np

sub = pd.read_csv("submissions/sub_v16_stratified_structural_synthesis_17col.csv")
print("Total rows:", len(sub))


# Check composite formula: mean of defined components
comp_defined = []
comp_vals = []

# Transport
trans_def = sub["transport_defined"] == True
bldg_def = sub["building_defined"] == True
poi_def = sub["poi_defined"] == True

# Mean of defined components
calc_score = np.zeros(len(sub))
counts = np.zeros(len(sub))

for col, flag in [("transport_gap", "transport_defined"), ("building_gap", "building_defined"), ("poi_gap", "poi_defined")]:
    mask = sub[flag] == True
    calc_score += np.where(mask, sub[col], 0.0)
    counts += np.where(mask, 1.0, 0.0)

calc_score /= np.maximum(counts, 1.0)
diff = np.abs(sub["coverage_gap_score"] - calc_score)

print(f"Max difference between coverage_gap_score and mean of defined components: {diff.max():.6f}")
print(f"Mean difference: {diff.mean():.6f}")
print(f"Number of rows with diff > 1e-4: {(diff > 1e-4).sum()}")

