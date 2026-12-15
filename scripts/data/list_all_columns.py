import pandas as pd

df = pd.read_csv("data/raw/northern-ca-strata-tract-table.csv", nrows=1)
for i, col in enumerate(df.columns):
    print(f"{i:3d}: {col}")
