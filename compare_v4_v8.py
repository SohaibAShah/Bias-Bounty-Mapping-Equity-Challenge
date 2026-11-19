import pandas as pd
import numpy as np

sub_v4 = pd.read_csv("submissions/sub_calibrated_v4_17col.csv")
sub_v5 = pd.read_csv("submissions/sub_v5_real_features_17col.csv")
sub_v6 = pd.read_csv("submissions/sub_v6_gbdt_ensemble_17col.csv")
sub_v7 = pd.read_csv("submissions/sub_v7_tabular_resnet_17col.csv")
sub_v8 = pd.read_csv("submissions/sub_v8_gbdt_dl_hybrid_17col.csv")

for s in [sub_v4, sub_v5, sub_v6, sub_v7, sub_v8]:
    s["GEOID"] = s["GEOID"].astype(str).str.zfill(11)

from src.feature_engineering import load_and_engineer_features
df_feat, _, _ = load_and_engineer_features()
df_feat["GEOID"] = df_feat["GEOID"].astype(str).str.zfill(11)

m = pd.merge(sub_v8[["GEOID", "coverage_gap_score"]].rename(columns={"coverage_gap_score": "v8"}), df_feat, on="GEOID")
m = pd.merge(m, sub_v4[["GEOID", "coverage_gap_score"]].rename(columns={"coverage_gap_score": "v4"}), on="GEOID")
m = pd.merge(m, sub_v5[["GEOID", "coverage_gap_score"]].rename(columns={"coverage_gap_score": "v5"}), on="GEOID")
m = pd.merge(m, sub_v6[["GEOID", "coverage_gap_score"]].rename(columns={"coverage_gap_score": "v6"}), on="GEOID")

pct_u = m["pct_urban"].fillna(0.8).values
rural = pct_u < 0.2
urban = pct_u >= 0.8

print("=== URBAN TRACTS (80.7% of dataset) ===")
print(f"V4 mean: {m.loc[urban, 'v4'].mean():.4f} | std: {m.loc[urban, 'v4'].std():.4f}")
print(f"V5 mean: {m.loc[urban, 'v5'].mean():.4f} | std: {m.loc[urban, 'v5'].std():.4f}")
print(f"V8 mean: {m.loc[urban, 'v8'].mean():.4f} | std: {m.loc[urban, 'v8'].std():.4f}")

print("\n=== RURAL TRACTS (19.3% of dataset) ===")
print(f"V4 mean: {m.loc[rural, 'v4'].mean():.4f} | std: {m.loc[rural, 'v4'].std():.4f}")
print(f"V5 mean: {m.loc[rural, 'v5'].mean():.4f} | std: {m.loc[rural, 'v5'].std():.4f}")
print(f"V8 mean: {m.loc[rural, 'v8'].mean():.4f} | std: {m.loc[rural, 'v8'].std():.4f}")

print("\n=== RURAL / URBAN RATIO ===")
print(f"V4 ratio: {m.loc[rural, 'v4'].mean() / m.loc[urban, 'v4'].mean():.3f}x")
print(f"V5 ratio: {m.loc[rural, 'v5'].mean() / m.loc[urban, 'v5'].mean():.3f}x")
print(f"V8 ratio: {m.loc[rural, 'v8'].mean() / m.loc[urban, 'v8'].mean():.3f}x")
print(f"Target on Leaderboard: 1.63x")
