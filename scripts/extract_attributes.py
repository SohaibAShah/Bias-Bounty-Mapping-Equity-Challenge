"""Per-tract attribute completeness of Overture roads (for the Bias Discovery writeup; package data only).

For every tract, clipped length (km, EPSG:5070) of each road class in the unfiltered roads layer,
total and with no primary name. A road without a name cannot be matched to a street address, so
dispatch and routing degrade even where the geometry exists.

Also segment counts and the same totals restricted to short segments (< 500 m), so long rural
lease/ranch roads tagged "residential" do not dominate the street-level measure.

Output: data/processed/attributes_v2/<region>.parquet (long format: GEOID, class, km, unnamed_km, n,
unnamed_n, km_short, unnamed_km_short).
"""
import sys
import time
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/processed/attributes_v2"
OUT.mkdir(parents=True, exist_ok=True)
BASE = "https://data.source.coop/humane-intelligence/bias-bounty-mapping-equity-challenge/reference"
REGIONS = ["eastern-wa", "northern-ca", "eastern-ok", "maricopa-az", "south-central-tx"]

if __name__ == "__main__":
    con = duckdb.connect()
    con.sql("INSTALL httpfs; LOAD httpfs; INSTALL spatial; LOAD spatial; SET threads=4;")
    for reg in sys.argv[1:] or REGIONS:
        out = OUT / f"{reg}.parquet"
        if out.exists():
            print(f"{reg}: exists", flush=True)
            continue
        t0 = time.time()
        url = lambda layer: f"'{BASE}/{reg}/{reg}-{layer}.parquet'"
        con.sql(f"CREATE OR REPLACE TABLE tracts AS SELECT GEOID, geometry AS geom FROM read_parquet({url('census-acs-housing')})")
        con.sql(f"""CREATE OR REPLACE TABLE r AS SELECT class, names.primary IS NULL AS unnamed, geometry AS geom,
                    ST_Length_Spheroid(ST_FlipCoordinates(geometry)) < 500 AS short
                    FROM read_parquet({url('overture-roads-unfiltered')})""")
        df = con.sql("""WITH x AS (
                SELECT t.GEOID, r.class, r.unnamed, r.short,
                       ST_Length(ST_Transform(ST_Intersection(r.geom, t.geom), 'EPSG:4326', 'EPSG:5070',
                                              always_xy := true)) / 1000 AS km
                FROM tracts t JOIN r ON ST_Intersects(r.geom, t.geom))
            SELECT GEOID, class, sum(km) AS km, coalesce(sum(km) FILTER (WHERE unnamed), 0) AS unnamed_km,
                   count(*) AS n, count(*) FILTER (WHERE unnamed) AS unnamed_n,
                   coalesce(sum(km) FILTER (WHERE short), 0) AS km_short,
                   coalesce(sum(km) FILTER (WHERE short AND unnamed), 0) AS unnamed_km_short
            FROM x GROUP BY GEOID, class""").df()
        df.insert(1, "region", reg)
        df.to_parquet(out, index=False)
        print(f"{reg}: {df.GEOID.nunique()} tracts, {len(df)} rows in {time.time() - t0:.0f}s", flush=True)
