import sys
import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sub_path = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "submissions/sub_ensemble_weighted.csv")
sample_path = ROOT / "data/raw/SampleSubmission.csv"

if not Path(sub_path).exists():
    print(f"Error: Submission file {sub_path} does not exist.")
    sys.exit(1)

sub = pd.read_csv(sub_path, dtype={"GEOID": str})
sub["GEOID"] = sub["GEOID"].astype(str).str.zfill(11)

sample = pd.read_csv(sample_path, dtype={"GEOID": str})
sample["GEOID"] = sample["GEOID"].astype(str).str.zfill(11)

assert len(sub) == len(sample) == 9794, f"Row count mismatch: expected 9,794, got {len(sub)}"
assert list(sub.columns) == list(sample.columns), f"Columns mismatch: expected {list(sample.columns)}, got {list(sub.columns)}"
assert (sub["GEOID"].values == sample["GEOID"].values).all(), "GEOID alignment mismatch!"

target_col = "coverage_gap_score"
assert not sub[target_col].isnull().any(), f"Target column '{target_col}' contains null values!"
assert sub[target_col].min() >= 0.0 and sub[target_col].max() <= 1.0, "Predictions fall outside the valid [0, 1] interval!"

# Check for any remaining nulls in other columns
null_counts = sub.isnull().sum()
assert null_counts.sum() == 0, f"Found nulls in columns: {null_counts[null_counts > 0].to_dict()}"

print("=" * 64)
print(" SUBMISSION INTEGRITY VERIFICATION: 100% SUCCESS")
print("=" * 64)
print(f"Target File      : {sub_path}")
print(f"Total Rows       : {len(sub):,}")
print(f"Total Columns    : {len(sub.columns)}")
print(f"Target Min       : {sub[target_col].min():.6f}")
print(f"Target Mean      : {sub[target_col].mean():.6f}")
print(f"Target Max       : {sub[target_col].max():.6f}")
print(f"Target Median    : {sub[target_col].median():.6f}")
print(f"Target 10th Pct  : {np.percentile(sub[target_col], 10):.6f}")
print(f"Target 90th Pct  : {np.percentile(sub[target_col], 90):.6f}")

print("\nMean Gap by Region:")
print(sub.groupby("region")[target_col].agg(["count", "mean", "std", "min", "max"]))

print("\nSample First 5 Rows:")
print(sub.head(5)[["GEOID", "region", "coverage_gap_score", "transport_gap", "building_gap", "poi_gap"]])
