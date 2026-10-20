import time
from src.feature_engineering import load_and_engineer_features

t0 = time.time()
print("Loading and engineering features...")
df, sample, feature_cols = load_and_engineer_features()

print(f"Dataset Shape: {df.shape}")
print(f"Total Feature Columns: {len(feature_cols)}")
print(f"Sample features: {feature_cols[:25]}")
print(f"Extracted overture_bldg_cnt non-null count: {df['overture_bldg_cnt'].notnull().sum():,} / {len(df)}")
print(f"Imputed overture_bldg_cnt non-null count: {df['overture_bldg_cnt_imputed'].notnull().sum():,} / {len(df)}")
print(f"Elapsed: {time.time() - t0:.2f}s")
