import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
data_dir = ROOT / "data" / "raw"

sample_path = data_dir / "SampleSubmission.csv"
if sample_path.exists():
    sample = pd.read_csv(sample_path, dtype={"GEOID": str})
    print("=" * 60)
    print("  COLUMN DTYPES & LEADING ZERO VERIFICATION")
    print("=" * 60)
    for col in sample.columns:
        print(f"  {col:30s}: {sample[col].dtype}")
    
    # Check leading zero retention on Arizona (04) tracts
    geoids_04 = [g for g in sample['GEOID'] if g.startswith('04')]
    print(f"\nGEOIDs starting with '04' (Arizona): {len(geoids_04)} tracts")
    assert len(geoids_04) > 0, "No Arizona tracts found starting with '04'! Leading zero dropped?"
    print(f"Sample GEOID '04': {geoids_04[0]} (length: {len(geoids_04[0])})")
    assert all(len(g) == 11 for g in sample['GEOID']), "Not all GEOIDs are exactly 11 digits!"
    print("--> 100% of GEOIDs are 11-digit strings. Leading zeros intact.")
