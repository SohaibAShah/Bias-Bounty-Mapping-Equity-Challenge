import pandas as pd
import glob

strata_f = glob.glob("data/raw/*-strata-tract-table.csv")[0]
df = pd.read_csv(strata_f, nrows=5)
print(f"Total columns in {strata_f}: {len(df.columns)}")
print("Building/housing related cols:", [c for c in df.columns if any(k in c.lower() for k in ["bldg", "build", "house", "unit", "pop", "road", "hwy", "poi", "facil"])])
print("Climate/hazard cols:", [c for c in df.columns if any(k in c.lower() for k in ["carbon", "usfs", "cvi", "svi", "fire", "heat", "drought"])][:20])
