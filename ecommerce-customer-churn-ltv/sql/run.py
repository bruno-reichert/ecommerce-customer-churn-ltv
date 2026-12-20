import sys
from pathlib import Path
import duckdb

if len(sys.argv) < 2:
    print("Usage: uv run python sql/run.py <path_to_sql_file>")
    sys.exit(1)

sql_file = Path(sys.argv[1])
if not sql_file.exists():
    print(f"Error: {sql_file} does not exist.")
    sys.exit(1)

content = sql_file.read_text(encoding="utf-8")

# Split by semicolon to support multiple queries in one file
# Ignores empty blocks/whitespace
queries = [q.strip() for q in content.split(";") if q.strip()]

print(f"\n==========================================")
print(f"🚀 Executing: {sql_file.name} ({len(queries)} query/queries)")
print(f"==========================================")

con = duckdb.connect()

for i, query in enumerate(queries, 1):
    print(f"\n--- Result #{i} ---")
    try:
        con.sql(query).show(max_rows=50)
    except Exception as e:
        print(f"❌ Error running query #{i}:\n{e}")