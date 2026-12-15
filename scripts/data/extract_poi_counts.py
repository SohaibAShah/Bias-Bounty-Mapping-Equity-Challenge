import duckdb
import pandas as pd
import time
import os

print("Connecting to DuckDB and loading spatial...")
con = duckdb.connect()
con.sql("INSTALL httpfs; LOAD httpfs;")
con.sql("INSTALL spatial; LOAD spatial;")

base = "https://data.source.coop/humane-intelligence/bias-bounty-mapping-equity-challenge"
regions = ["eastern-wa", "northern-ca", "eastern-ok", "maricopa-az", "south-central-tx"]

poi_dfs = []
for reg in regions:
    t0 = time.time()
    tract_url = f"{base}/reference/{reg}/{reg}-census-acs-housing.parquet"
    poi_url = f"{base}/reference/{reg}/{reg}-overture-pois.parquet"
    
    print(f"Extracting Overture POIs for {reg}...")
    query = f"""
    WITH tracts AS (
        SELECT GEOID, geometry AS geom
        FROM read_parquet('{tract_url}')
    ),
    pois AS (
        SELECT id, geometry AS geom
        FROM read_parquet('{poi_url}')
    )
    SELECT t.GEOID, count(p.id) as overture_poi_cnt
    FROM tracts t
    LEFT JOIN pois p ON ST_Intersects(t.geom, p.geom)
    GROUP BY t.GEOID
    """
    df_poi = con.sql(query).df()
    print(f"  -> Extracted {len(df_poi)} tracts in {time.time() - t0:.1f}s")
    poi_dfs.append(df_poi)

all_pois = pd.concat(poi_dfs, ignore_index=True)
all_pois["GEOID"] = all_pois["GEOID"].astype(str).str.split(".").str[0].str.zfill(11)
all_pois.to_csv("data/raw/overture_poi_counts.csv", index=False)
print("Saved all POI counts to data/raw/overture_poi_counts.csv!")
print(all_pois.describe())
