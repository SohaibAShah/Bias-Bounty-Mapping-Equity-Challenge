import pandas as pd
import numpy as np
from src.feature_engineering import load_and_engineer_features

df_feat, sample, _ = load_and_engineer_features()
df_feat["GEOID"] = df_feat["GEOID"].astype(str).str.zfill(11)

def audit(path, name):
    sub = pd.read_csv(path)
    sub["GEOID"] = sub["GEOID"].astype(str).str.zfill(11)
    m = pd.merge(sub, df_feat, on="GEOID")
    
    y = m["coverage_gap_score"].values
    
    # Rural vs Urban
    pct_u = m["pct_urban"].fillna(0.8).values
    urban = pct_u >= 0.8
    rural = pct_u < 0.2
    ru_ratio = y[rural].mean() / y[urban].mean()
    
    # SVI
    svi = m["svi_overall"].fillna(0.5).values
    high_svi = svi > 0.75
    low_svi = svi < 0.25
    svi_ratio = y[high_svi].mean() / y[low_svi].mean()
    
    # Tribal
    trib = m["tribal_any"].fillna(0).values
    tribal = trib > 0
    non_tribal = trib == 0
    tribal_ratio = y[tribal].mean() / y[non_tribal].mean()

    # Climate CVI
    cvi = m["cvi_overall"].fillna(0.5).values
    high_cvi = cvi > 0.75
    low_cvi = cvi < 0.25
    cvi_ratio = y[high_cvi].mean() / y[low_cvi].mean()
    
    print(f"=== {name} ===")
    print(f"Mean: {y.mean():.4f}, Std: {y.std():.4f}")
    print(f"Rural vs Urban       : {ru_ratio:.2f}x (Target: ~1.63x)")
    print(f"High vs Low SVI      : {svi_ratio:.2f}x (Target: ~1.46x)")
    print(f"High vs Low CVI      : {cvi_ratio:.2f}x (Target: ~1.44x)")
    print(f"Tribal vs Non-Tribal : {tribal_ratio:.2f}x (Target: ~1.23x)")
    print()

audit("submissions/sub_calibrated_v4_17col.csv", "V4 Vertex Opt (Scored 0.085397)")
audit("submissions/sub_v5_real_features_17col.csv", "V5 Real Features")
audit("submissions/sub_v6_gbdt_ensemble_17col.csv", "V6 GBDT Ensemble")
audit("submissions/sub_v7_tabular_resnet_17col.csv", "V7 Tabular ResNet")
audit("submissions/sub_v8_gbdt_dl_hybrid_17col.csv", "V8 GBDT+DL Hybrid (Scored 0.086112)")
