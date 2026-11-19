import duckdb

con = duckdb.connect()
con.execute("INSTALL httpfs; LOAD httpfs;")
con.execute("SET s3_region='us-west-2';")
con.execute("SET s3_url_style='path';")

# Let's test candidate paths
test_paths = [
    "s3://us-west-2.opendata.source.coop/humane-intelligence/bias-bounty-mapping-equity-challenge/*coverage-gap*",
    "s3://us-west-2.opendata.source.coop/humane-intelligence/bias-bounty-mapping-equity-challenge/*/*coverage-gap*",
    "s3://us-west-2.opendata.source.coop/humane-intelligence/bias-bounty-mapping-equity-challenge/*/*/*coverage-gap*",
    "s3://us-west-2.opendata.source.coop/humane-intelligence/bias-bounty-mapping-equity-challenge/reference/*/*coverage-gap*",
    "s3://us-west-2.opendata.source.coop/humane-intelligence/bias-bounty-mapping-equity-challenge/scoring/*",
    "s3://us-west-2.opendata.source.coop/humane-intelligence/bias-bounty-mapping-equity-challenge/reliabl/*",
    "s3://us-west-2.opendata.source.coop/humane-intelligence/bias-bounty-mapping-equity-challenge/ground-truth/*",
]

for p in test_paths:
    try:
        res = con.execute(f"SELECT file FROM glob('{p}')").fetchall()
        if res:
            print(f"MATCH on {p}:")
            for r in res:
                print("  ->", r[0])
    except Exception as e:
        pass
print("Search complete.")
