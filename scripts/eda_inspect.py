import glob
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
data_dir = ROOT / "data" / "raw"

sample_path = data_dir / "SampleSubmission.csv"
sample = pd.read_csv(sample_path, dtype={"GEOID": str})
print(f"Sample Submission shape: {sample.shape}")
print(f"Regions:\n{sample['region'].value_counts()}")
print("\nFirst 3 rows:")
print(sample.head(3))
