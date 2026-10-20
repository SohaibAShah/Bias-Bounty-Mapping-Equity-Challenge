import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
data_dir = ROOT / "data" / "raw"

sample_path = data_dir / "SampleSubmission.csv"
if sample_path.exists():
    sample = pd.read_csv(sample_path, dtype={"GEOID": str})
    print("=" * 60)
    print("  CATEGORICAL DISTRIBUTION: REGIONS & DEFINED FLAGS")
    print("=" * 60)
    print("\nRegional breakdown:")
    print(sample["region"].value_counts(dropna=False))
    
    defined_cols = [c for c in sample.columns if c.endswith("_defined") or c.startswith("defined_")]
    print(f"\nComponent definition flags ({len(defined_cols)}):")
    for col in defined_cols:
        counts = sample[col].value_counts().to_dict()
        print(f"  {col:25s}: {counts}")
