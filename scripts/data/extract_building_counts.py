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

out_dir = "data/raw"
os.makedirs(out_dir, exist_ok=True)

for reg in regions:
    out_file = f"{out_dir}/overture_building_counts_{reg}.csv"
    if os.path.exists(out_file):
        print(f"Skipping {reg}, already exists: {out_file}")
        continue
        
    t0 = time.time()
    tract_url = f"{base}/reference/{reg}/{reg}-census-acs-housing.parquet"
    bldg_url = f"{base}/reference/{reg}/{reg}-overture-buildings.parquet"
    
    print(f"\n========================================================")
    print(f"  Extracting Overture Building Counts for {reg}...")
    print(f"========================================================")
    
    query = f"""
    WITH tracts AS (
        SELECT 
            GEOID, 
            geometry AS geom,
            bbox.xmin AS t_xmin,
            bbox.ymin AS t_ymin,
            bbox.xmax AS t_xmax,
            bbox.ymax AS t_ymax
        FROM read_parquet('{tract_url}')
    ),
    bldgs AS (
        SELECT 
            (bbox.xmin + bbox.xmax)/2 AS bx,
            (bbox.ymin + bbox.ymax)/2 AS by
        FROM read_parquet('{bldg_url}')
    )
    SELECT t.GEOID, count(b.bx) as overture_bldg_cnt
    FROM tracts t
    LEFT JOIN bldgs b ON 
        b.bx BETWEEN t.t_xmin AND t.t_xmax 
        AND b.by BETWEEN t.t_ymin AND t.t_ymax
        AND ST_Within(ST_Point(b.bx, b.by), t.geom)
    GROUP BY t.GEOID
    """
    df_bldg = con.sql(query).df()
    df_bldg["GEOID"] = df_bldg["GEOID"].astype(str).str.split(".").str[0].str.zfill(11)
    df_bldg.to_csv(out_file, index=False)
    print(f"  -> Extracted {len(df_bldg)} tracts for {reg} in {time.time() - t0:.1f}s")
    print(f"  -> Saved to {out_file}")

# Combine all regions if all exist
all_files = [f"{out_dir}/overture_building_counts_{reg}.csv" for reg in regions]
if all(os.path.exists(f) for f in all_files):
    dfs = [pd.read_csv(f) for f in all_files]
    all_bldgs = pd.concat(dfs, ignore_index=True)
    all_bldgs.to_csv(f"{out_dir}/overture_building_counts.csv", index=False)
    print(f"\nAll 5 regions combined into {out_dir}/overture_building_counts.csv!")
    print(all_bldgs.describe())
