import duckdb

con = duckdb.connect()
con.execute("INSTALL httpfs; LOAD httpfs;")
con.execute("SET s3_region='us-west-2';")
con.execute("SET s3_url_style='path';")

all_files = con.execute("""
    SELECT file 
    FROM glob('s3://us-west-2.opendata.source.coop/humane-intelligence/bias-bounty-mapping-equity-challenge/**')
""").fetchall()

print(f"Total files: {len(all_files)}")
# Group by top-level folder
folders = {}
for f in all_files:
    path = f[0].replace('s3://us-west-2.opendata.source.coop/humane-intelligence/bias-bounty-mapping-equity-challenge/', '')
    parts = path.split('/')
    top = parts[0]
    folders.setdefault(top, []).append(path)

for top, files in folders.items():
    print(f"\nFolder '{top}' ({len(files)} files):")
    for f in sorted(files)[:15]:
        print("  -", f)
    if len(files) > 15:
        print(f"  ... and {len(files) - 15} more files")
