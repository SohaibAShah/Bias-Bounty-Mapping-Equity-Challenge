"""Per-tract Overture quantities that enter the coverage-gap formula (package data only).

For every scored tract:
  - buildings: count by centroid-in-tract, split by the primary upstream source dataset
  - roads: length (km, EPSG:5070) of the scored highway classes (motorway/trunk/primary/secondary),
           per class, plus all-class length
  - pois: total count, and counts for the scored HIFLD-matched categories (fire, EMS, schools)

Output: data/processed/structural/<region>.parquet, one row per tract.
"""
import sys
import time
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/processed/structural"
OUT.mkdir(parents=True, exist_ok=True)
BASE = "https://data.source.coop/humane-intelligence/bias-bounty-mapping-equity-challenge/reference"
REGIONS = ["eastern-wa", "northern-ca", "eastern-ok", "maricopa-az", "south-central-tx"]
SCHOOLS = ("elementary_school", "middle_school", "high_school", "school", "private_school", "public_school")
HWY = ("motorway", "trunk", "primary", "secondary")
DATASETS = {"OpenStreetMap": "osm", "Microsoft ML Buildings": "ms", "Esri Community Maps": "esri",
            "Google Open Buildings": "google", "USGS Lidar": "lidar"}


def connect():
    con = duckdb.connect()
    con.sql("INSTALL httpfs; LOAD httpfs; INSTALL spatial; LOAD spatial;")
    con.sql("SET threads=4;")
    return con


def extract(con, reg):
    url = lambda layer: f"'{BASE}/{reg}/{reg}-{layer}.parquet'"
    t0 = time.time()
    con.sql(f"""CREATE OR REPLACE TABLE tracts AS
        SELECT GEOID, housing_units, geometry AS geom,
               ST_Area(ST_Transform(geometry, 'EPSG:4326', 'EPSG:5070', always_xy := true)) / 1e6 AS area_km2
        FROM read_parquet({url('census-acs-housing')})""")

    # Buildings: centroid of bbox + primary source dataset; join point-in-polygon.
    con.sql(f"""CREATE OR REPLACE TABLE b AS
        SELECT ST_Point((bbox.xmin + bbox.xmax) / 2, (bbox.ymin + bbox.ymax) / 2) AS pt,
               sources[1].dataset AS ds
        FROM read_parquet({url('overture-buildings')})""")
    ds_cols = ", ".join(f"count(*) FILTER (WHERE b.ds = '{k}') AS bldg_{v}" for k, v in DATASETS.items())
    bld = con.sql(f"""SELECT t.GEOID, count(b.pt) AS bldg_total, {ds_cols}
        FROM tracts t LEFT JOIN b ON ST_Within(b.pt, t.geom) GROUP BY t.GEOID""").df()
    print(f"  {reg}: buildings done {time.time() - t0:.0f}s", flush=True)

    # Roads: clipped length per class.
    con.sql(f"""CREATE OR REPLACE TABLE r AS
        SELECT class, geometry AS geom FROM read_parquet({url('overture-roads')})""")
    cls_cols = ", ".join(f"coalesce(sum(len) FILTER (WHERE class = '{c}'), 0) AS road_km_{c}" for c in HWY)
    hwy_in = ", ".join(f"'{c}'" for c in HWY)
    rd = con.sql(f"""WITH x AS (
            SELECT t.GEOID, r.class,
                   ST_Length(ST_Transform(ST_Intersection(r.geom, t.geom), 'EPSG:4326', 'EPSG:5070',
                                          always_xy := true)) / 1000 AS len
            FROM tracts t JOIN r ON ST_Intersects(r.geom, t.geom))
        SELECT GEOID, {cls_cols},
               coalesce(sum(len) FILTER (WHERE class IN ({hwy_in})), 0) AS road_km_hwy,
               sum(len) AS road_km_all
        FROM x GROUP BY GEOID""").df()
    print(f"  {reg}: roads done {time.time() - t0:.0f}s", flush=True)

    # POIs.
    con.sql(f"""CREATE OR REPLACE TABLE p AS
        SELECT categories.primary AS cat, confidence, geometry AS geom
        FROM read_parquet({url('overture-pois')})""")
    sch = ", ".join(f"'{s}'" for s in SCHOOLS)
    poi = con.sql(f"""SELECT t.GEOID, count(p.cat) AS poi_total,
               count(*) FILTER (WHERE p.confidence >= 0.5) AS poi_conf50,
               count(*) FILTER (WHERE p.cat = 'fire_department') AS poi_fire,
               count(*) FILTER (WHERE p.cat = 'ambulance_and_ems_services') AS poi_ems,
               count(*) FILTER (WHERE p.cat IN ({sch})) AS poi_schools,
               count(*) FILTER (WHERE p.cat = 'hospital') AS poi_hospital
        FROM tracts t LEFT JOIN p ON ST_Within(p.geom, t.geom) GROUP BY t.GEOID""").df()
    print(f"  {reg}: pois done {time.time() - t0:.0f}s", flush=True)

    tr = con.sql("SELECT GEOID, housing_units, area_km2 FROM tracts").df()
    df = tr.merge(bld, on="GEOID", how="left").merge(rd, on="GEOID", how="left").merge(poi, on="GEOID", how="left")
    df = df.fillna({c: 0 for c in df.columns if c.startswith("road_km")})
    df.insert(1, "region", reg)
    df.to_parquet(OUT / f"{reg}.parquet", index=False)
    print(f"  {reg}: {len(df)} tracts saved in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    regs = sys.argv[1:] or REGIONS
    con = connect()
    for reg in regs:
        if (OUT / f"{reg}.parquet").exists():
            print(f"  {reg}: exists, skipping", flush=True)
            continue
        extract(con, reg)
