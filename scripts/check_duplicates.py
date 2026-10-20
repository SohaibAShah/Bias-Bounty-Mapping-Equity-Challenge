import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
data_dir = ROOT / "data" / "raw"

sample_path = data_dir / "SampleSubmission.csv"
if sample_path.exists():
    sample = pd.read_csv(sample_path, dtype={"GEOID": str})
    print("=" * 60)
    print("  DUPLICATE CHECK: GEOID & ROW LEVEL")
    print("=" * 60)
    print(f"Total rows: {len(sample):,}")
    print(f"Unique GEOIDs: {sample['GEOID'].nunique():,}")
    dupes = len(sample) - sample["GEOID"].nunique()
    print(f"Duplicate GEOIDs: {dupes}")
    assert dupes == 0, f"Found {dupes} duplicate GEOIDs!"
    print("--> 100% Unique GEOIDs verified. Zero duplicates.")
