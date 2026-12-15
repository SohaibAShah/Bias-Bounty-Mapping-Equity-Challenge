import duckdb
import time

con = duckdb.connect()
con.sql("INSTALL httpfs; LOAD httpfs;")
con.sql("INSTALL spatial; LOAD spatial;")

base = "https://data.source.coop/humane-intelligence/bias-bounty-mapping-equity-challenge"
tract_url = f"{base}/reference/northern-ca/northern-ca-census-acs-housing.parquet"
bldg_url = f"{base}/reference/northern-ca/northern-ca-overture-buildings.parquet"

print("Testing bounding-box prefiltered building join on Northern CA...")
t0 = time.time()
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
    LIMIT 200000
)
SELECT t.GEOID, count(*) as bldg_cnt
FROM tracts t
JOIN bldgs b ON 
    b.bx BETWEEN t.t_xmin AND t.t_xmax 
    AND b.by BETWEEN t.t_ymin AND t.t_ymax
    AND ST_Within(ST_Point(b.bx, b.by), t.geom)
GROUP BY t.GEOID
LIMIT 5
"""

res = con.sql(query).df()
print(f"Processed 200,000 buildings in {time.time() - t0:.2f}s:")
print(res)
