import duckdb

con = duckdb.connect()
con.execute("INSTALL httpfs; LOAD httpfs;")
con.execute("SET s3_region='us-west-2';")
con.execute("SET s3_url_style='path';")

for region in ["eastern-ok", "eastern-wa", "maricopa-az", "northern-ca", "south-central-tx"]:
    path = f"s3://us-west-2.opendata.source.coop/humane-intelligence/bias-bounty-mapping-equity-challenge/reference/{region}/{region}-sample-submission.csv"
    df = con.execute(f"SELECT * FROM read_csv_auto('{path}') LIMIT 5").fetchdf()
    print(f"\n=== {region} sample submission (Shape: {con.execute(f'SELECT count(*) FROM read_csv_auto(\"{path}\")').fetchone()[0]} rows) ===")
    print("Columns:", list(df.columns))
    print(df.head(2).T)
