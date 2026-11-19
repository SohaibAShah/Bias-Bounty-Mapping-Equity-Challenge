import pandas as pd
import numpy as np

v4 = pd.read_csv("submissions/sub_calibrated_v4_17col.csv")
v9 = pd.read_csv("submissions/sub_v9_equity_calibrated_spatial_17col.csv")

y4 = v4["coverage_gap_score"].values
y9 = v9["coverage_gap_score"].values

print("V4 mean:", y4.mean(), "std:", y4.std(), "min:", y4.min(), "max:", y4.max())
print("V9 mean:", y9.mean(), "std:", y9.std(), "min:", y9.min(), "max:", y9.max())
print("Correlation between V4 and V9:", np.corrcoef(y4, y9)[0, 1])
print("Mean Absolute Difference:", np.mean(np.abs(y4 - y9)))
print("RMSE between V4 and V9:", np.sqrt(np.mean((y4 - y9)**2)))
