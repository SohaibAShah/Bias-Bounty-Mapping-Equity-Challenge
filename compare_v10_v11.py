import pandas as pd
import numpy as np

df10 = pd.read_csv("submissions/sub_v10_multimodal_equity_ensemble_17col.csv")
df11 = pd.read_csv("submissions/sub_v11_exact_scorecard_ensemble_17col.csv")

y10 = df10["coverage_gap_score"].values
y11 = df11["coverage_gap_score"].values

print("V10 mean:", y10.mean(), "std:", y10.std(), "min:", y10.min(), "max:", y10.max())
print("V11 mean:", y11.mean(), "std:", y11.std(), "min:", y11.min(), "max:", y11.max())

diff = y11 - y10
print("Mean difference (V11 - V10):", diff.mean())
print("Std difference:", diff.std())
print("RMSE between V10 and V11:", np.sqrt(np.mean(diff**2)))
