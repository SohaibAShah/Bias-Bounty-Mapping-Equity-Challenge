import pandas as pd
import glob

strata_files = glob.glob("data/raw/*-strata-tract-table.csv")
df = pd.read_csv(strata_files[0], nrows=10)
print(f"Total columns in {strata_files[0]}: {len(df.columns)}")

keywords = ["hifld", "cbp", "tiger", "ms", "micro", "build", "road", "poi", "estab", "fire", "school", "ems", "hwy"]
matches = {}
for kw in keywords:
    matches[kw] = [c for c in df.columns if kw in c.lower()]

for kw, cols in matches.items():
    if cols:
        print(f"\nKeyword '{kw}':")
        for c in cols:
            print("  -", c)
