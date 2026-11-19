import pandas as pd
import numpy as np
from src.feature_engineering import load_and_engineer_features

df_feat, sample, _ = load_and_engineer_features()
print("cvi_overall summary:")
print(df_feat["cvi_overall"].describe())
print("cvi_overall percentiles:", np.nanpercentile(df_feat["cvi_overall"], [0, 10, 25, 50, 75, 90, 100]))
