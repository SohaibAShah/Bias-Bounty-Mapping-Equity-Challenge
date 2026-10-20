import duckdb
import pandas as pd
import time

print("Connecting to DuckDB and loading spatial...")
con = duckdb.connect()
con.sql("INSTALL httpfs; LOAD httpfs;")
con.sql("INSTALL spatial; LOAD spatial;")

base = "https://data.source.coop/humane-intelligence/bias-bounty-mapping-equity-challenge"
regions = ["eastern-wa", "northern-ca", "eastern-ok", "maricopa-az", "south-central-tx"]

road_dfs = []
for reg in regions:
    t0 = time.time()
    tract_url = f"{base}/reference/{reg}/{reg}-census-acs-housing.parquet"
    road_url = f"{base}/reference/{reg}/{reg}-overture-roads.parquet"
    
    print(f"Extracting Overture Highways for {reg}...")
    query = f"""
    WITH tracts AS (
        SELECT GEOID, geometry AS geom
        FROM read_parquet('{tract_url}')
    ),
    highways AS (
        SELECT id, class, geometry AS geom
        FROM read_parquet('{road_url}')
        WHERE class IN ('motorway', 'trunk', 'primary', 'secondary')
    )
    SELECT 
        t.GEOID, 
        count(h.id) as overture_hwy_seg_cnt
    FROM tracts t
    LEFT JOIN highways h ON ST_Intersects(t.geom, h.geom)
    GROUP BY t.GEOID
    """
    df_road = con.sql(query).df()
    print(f"  -> Extracted {len(df_road)} tracts in {time.time() - t0:.1f}s")
    road_dfs.append(df_road)

all_roads = pd.concat(road_dfs, ignore_index=True)
all_roads["GEOID"] = all_roads["GEOID"].astype(str).str.split(".").str[0].str.zfill(11)
all_roads.to_csv("data/raw/overture_highway_counts.csv", index=False)
print("Saved all highway counts to data/raw/overture_highway_counts.csv!")
print(all_roads.describe())
