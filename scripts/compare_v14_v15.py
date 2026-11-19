import pandas as pd
import numpy as np

v14 = pd.read_csv("submissions/sub_v14_parabolic_apex_mu629_17col.csv")
v15 = pd.read_csv("submissions/sub_v15_physically_guided_apex_17col.csv")

y14 = v14["coverage_gap_score"].values
y15 = v15["coverage_gap_score"].values

diff = y15 - y14
print("V14 vs V15 Comparison:")
print(f"  V14 Mean: {y14.mean():.6f}, Std: {y14.std():.6f}")
print(f"  V15 Mean: {y15.mean():.6f}, Std: {y15.std():.6f}")
print(f"  Correlation(y14, y15): {np.corrcoef(y14, y15)[0, 1]:.6f}")
print(f"  Max Diff: {np.abs(diff).max():.6f}, Mean Abs Diff: {np.abs(diff).mean():.6f}")
print(f"  Std of Diff: {diff.std():.6f}")
