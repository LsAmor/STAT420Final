import sys
from pathlib import Path

import duckdb

EXPECTED_ROWS = 64_911_906

project_dir = Path(__file__).resolve().parent
csv_path = project_dir /  "export.csv"

if not csv_path.is_file():
    raise SystemExit(f"input CSV file does not exist: {csv_path}")


out = project_dir / "events.parquet"
tmp = out.with_name("events.tmp.parquet")
tmp.unlink(missing_ok=True)

csv_sql_path = csv_path.as_posix().replace("'", "''")
tmp_sql_path = tmp.as_posix().replace("'", "''")

con = duckdb.connect()
con.execute("SET TimeZone = 'UTC'")

con.execute(f"""
    COPY(
        SELECT customer_id,
        account_id,
        ed_id,
        event_name,
        event_timestamp AS ts,
        journey_steps_until_end AS step 
        FROM read_csv('{csv_sql_path}', header = true, columns={{
        "customer_id": "BIGINT",
        "account_id": "BIGINT",
        "ed_id": "INTEGER",
        "event_name": "VARCHAR",
        "event_timestamp": "TIMESTAMPTZ",
        "journey_steps_until_end": "INTEGER",
        }})
    )TO'{tmp_sql_path}'(FORMAT parquet, COMPRESSION zstd)
""")

n, n_null_ts, ts_min, ts_max = con.execute(f"""
    SELECT count(*), count(*) - count(ts), min(ts), max(ts)
    FROM read_parquet('{tmp_sql_path}')
""").fetchone()
con.close()

print(f"rows:{n:,}(expected {EXPECTED_ROWS:,})")
print(f"missing timestamps:{n_null_ts:,}(null timestamps)")
print(f"time range(UTC):{ts_min} to {ts_max}")

problems = []
if n != EXPECTED_ROWS:
    problems.append(f"row count mismatch:{n-EXPECTED_ROWS:+,}")
if n_null_ts != 0:
    problems.append(f"{n_null_ts:,} events without a timestamp")
if problems:
    raise SystemExit(f"Check failed, {out.name} left unchanged"
                     f"unchecked file kept at{tmp.name}):"+";".join(problems))

tmp.replace(out)
print(f"wrote{out}")