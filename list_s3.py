import duckdb

con = duckdb.connect()
con.execute("INSTALL httpfs; LOAD httpfs;")
con.execute("SET s3_region='us-west-2';")
con.execute("SET s3_url_style='path';")

try:
    print("Querying S3 bucket structure via glob...")
    files = con.execute("""
        SELECT file 
        FROM glob('s3://us-west-2.opendata.source.coop/humane-intelligence/bias-bounty-mapping-equity-challenge/**')
        LIMIT 100
    """).fetchall()
    for f in files:
        print(f[0])
except Exception as e:
    print("Error with glob on S3:", e)
