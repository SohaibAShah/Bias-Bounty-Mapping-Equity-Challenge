import os
import glob
import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
data_dir = ROOT / "data" / "raw"

print("=" * 72)
print("  DEEP EXPLORATORY DATA ANALYSIS (EDA) - BIAS BOUNTY TRACT STRATA")
print("=" * 72)

sample_path = data_dir / "SampleSubmission.csv"
if sample_path.exists():
    sample = pd.read_csv(sample_path, dtype={"GEOID": str})
    sample["GEOID"] = sample["GEOID"].astype(str).str.zfill(11)
    print(f"\n[1] Sample Submission Overview:")
    print(f"  Total Scored Tracts : {len(sample):,}")
    print(f"  Regions              : {sample['region'].value_counts().to_dict()}")
    print(f"  Columns              : {list(sample.columns)}")

# Load and audit strata files
strata_files = sorted(glob.glob(str(data_dir / "*-strata-tract-table.csv")))
print(f"\n[2] Strata Files Detected ({len(strata_files)}):")

dfs = []
for f in strata_files:
    fname = Path(f).name
    reg_name = fname.replace("-strata-tract-table.csv", "")
    df_reg = pd.read_csv(f, dtype={"GEOID": str}, low_memory=False)
    df_reg["GEOID"] = df_reg["GEOID"].astype(str).str.zfill(11)
    df_reg["region"] = reg_name
    print(f"  - {reg_name:20s}: {len(df_reg):,} rows × {df_reg.shape[1]} columns")
    dfs.append(df_reg)

if dfs:
    combined_strata = pd.concat(dfs, ignore_index=True)
    print(f"\n[3] Combined Strata Space:")
    print(f"  Total Tracts        : {len(combined_strata):,}")
    print(f"  Total Features      : {combined_strata.shape[1]}")
    
    # Check demographic indicators
    if "pop_total" in combined_strata.columns:
        print(f"\n[4] Demographics & Population:")
        print(f"  Total Population Across Studied Tracts: {combined_strata['pop_total'].sum():,.0f}")
        print(f"  Mean Tract Population                 : {combined_strata['pop_total'].mean():,.1f}")
        print(f"  Zero-Population Tracts (Edge/Wild)    : {(combined_strata['pop_total'] == 0).sum():,}")
        
    # Check Social Vulnerability Index
    svi_cols = [c for c in combined_strata.columns if "svi" in c.lower()]
    print(f"\n[5] CDC Social Vulnerability Index (SVI) Metrics ({len(svi_cols)} columns):")
    if "svi_overall" in combined_strata.columns:
        print(f"  SVI Overall - Mean: {combined_strata['svi_overall'].mean():.3f}, Median: {combined_strata['svi_overall'].median():.3f}")
        print(f"  High Vulnerability (>0.75): {(combined_strata['svi_overall'] > 0.75).mean():.1%}")

    # Check Climate Vulnerability Index
    cvi_cols = [c for c in combined_strata.columns if "cvi" in c.lower()]
    print(f"\n[6] Climate Vulnerability Index (CVI) Metrics ({len(cvi_cols)} columns):")
    if "cvi_overall" in combined_strata.columns:
        print(f"  CVI Overall - Mean: {combined_strata['cvi_overall'].mean():.3f}, Median: {combined_strata['cvi_overall'].median():.3f}")

    # Check Urban-Rural classifications
    ur_cols = [c for c in combined_strata.columns if any(u in c.lower() for u in ["ur_", "ruca", "rucc"])]
    print(f"\n[7] Urban-Rural Classifications ({len(ur_cols)} columns): {ur_cols}")
    if "ur_class" in combined_strata.columns:
        print("  UR Class Distribution:")
        print(combined_strata["ur_class"].value_counts(dropna=False))

    # Check Tribal lands
    tribal_cols = [c for c in combined_strata.columns if "tribal" in c.lower()]
    print(f"\n[8] Tribal Territory Indicators: {tribal_cols}")
    if "tribal_any" in combined_strata.columns:
        print("  Tribal Status Distribution:")
        print(combined_strata["tribal_any"].value_counts(dropna=False))

print("\n" + "=" * 72)
print("  DEEP EDA COMPLETED SUCCESSFULLY")
print("=" * 72)
