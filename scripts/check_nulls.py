import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
data_dir = ROOT / "data" / "raw"

sample_path = data_dir / "SampleSubmission.csv"
if sample_path.exists():
    sample = pd.read_csv(sample_path, dtype={"GEOID": str})
    print("=" * 60)
    print("  SAMPLE SUBMISSION NULL AUDIT")
    print("=" * 60)
    print(f"Total Rows: {len(sample):,}")
    nulls = sample.isnull().sum()
    print("Null count across columns:")
    for col, n in nulls.items():
        if n > 0:
            print(f"  {col:30s}: {n} ({n/len(sample):.2%})")
    if nulls.sum() == 0:
        print("  --> ZERO NULLS DETECTED in SampleSubmission.csv! Clean.")
else:
    print(f"Sample submission not found at {sample_path}")
