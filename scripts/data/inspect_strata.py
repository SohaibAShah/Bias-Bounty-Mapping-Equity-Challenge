import pandas as pd
import glob

strata_files = glob.glob("data/raw/*-strata-tract-table.csv")
df = pd.read_csv(strata_files[0])
print("Columns in strata table:")
for c in sorted(df.columns):
    if any(k in c.lower() for k in ["svi", "vuln", "hazard", "clim", "cvi", "rural", "urban", "ur_"]):
        print("  -", c)

print("\nSample values:")
cols_to_show = [c for c in df.columns if any(k in c.lower() for k in ["svi", "vuln", "hazard", "clim", "cvi", "ur_class"])]
print(df[cols_to_show].head(5))
