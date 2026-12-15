import duckdb

con = duckdb.connect()
con.execute("INSTALL httpfs; LOAD httpfs;")
con.execute("SET s3_region='us-west-2';")
con.execute("SET s3_url_style='path';")

all_files = con.execute("""
    SELECT file 
    FROM glob('s3://us-west-2.opendata.source.coop/humane-intelligence/bias-bounty-mapping-equity-challenge/**')
""").fetchall()

print(f"Total files found in S3 bucket: {len(all_files)}")
for f in all_files:
    fname = f[0]
    if any(k in fname.lower() for k in ["sample", "submission", "gap", "reliabl", "ground"]):
        print("  ->", fname)
