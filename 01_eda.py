import os
import duckdb
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path



folder = os.path.dirname(os.path.abspath(__file__))
parquet_file = os.path.join(folder, "events.parquet")
dictionary_file = os.path.join(folder, "event-definitions.csv")
out = os.path.join(folder, "eda_output")

missing_files = []
for f in [parquet_file, dictionary_file]:
    if not os.path.isfile(f):
        missing_files.append(f)
if len(missing_files) > 0:
    raise SystemExit("Input file not found:\n" + "\n".join(missing_files))

os.makedirs(out, exist_ok=True)

con = duckdb.connect()
con.execute("SET TimeZone = 'UTC'")
con.execute(f"CREATE VIEW raw AS SELECT * FROM read_parquet('{parquet_file}')")

ts_type = con.execute("SELECT typeof(ts) FROM raw LIMIT 1").fetchone()[0]
print("type of ts:", ts_type)
if ts_type != "TIMESTAMP WITH TIME ZONE":
    raise SystemExit("ts is " + ts_type + ", expected TIMESTAMP WITH TIME ZONE (UTC); rerun 00_convert.py")

print("\n1. Size, time range and field quality")

overview = con.execute("""
    SELECT count(*) AS n_rows,
           count(DISTINCT customer_id) AS n_customers,
           count(DISTINCT account_id) AS n_accounts,
           count(DISTINCT (customer_id, account_id)) AS n_customer_account_pairs,
           count(DISTINCT ed_id) AS n_ed_id,
           count(DISTINCT event_name) AS n_event_name,
           min(ts) AS first_event,
           max(ts) AS last_event,
           typeof(min(ts)) AS ts_type,
           current_setting('TimeZone') AS time_zone
    FROM raw
""").df()
print(overview.T)
overview.to_csv(os.path.join(out, "01_overview.csv"), index=False)

missing = con.execute("""
    SELECT count(*) - count(customer_id) AS customer_id_missing,
           count(*) - count(account_id) AS account_id_missing,
           count(*) - count(ed_id) AS ed_id_missing,
           count(*) - count(event_name) AS event_name_missing,
           count(*) - count(ts) AS ts_missing,
           count(*) - count(step) AS step_missing,
           count(*) AS n_rows
    FROM raw
""").df()
print(missing.T)
missing.to_csv(os.path.join(out, "02_missing_values.csv"), index=False)

key_missing = (missing["customer_id_missing"][0] + missing["account_id_missing"][0]
               + missing["ts_missing"][0])
if key_missing > 0:
    raise SystemExit("customer_id, account_id or ts has missing values: decide how to handle them first")
print("customer_id, account_id and ts have no missing values")

id_name = con.execute("""
    SELECT ed_id, event_name, count(*) AS n_rows
    FROM raw
    GROUP BY ed_id, event_name
    ORDER BY ed_id
""").df()
print(id_name)
id_name.to_csv(os.path.join(out, "03_ed_id_event_name.csv"), index=False)

names_per_id = id_name.groupby("ed_id")["event_name"].nunique()
ids_per_name = id_name.groupby("event_name")["ed_id"].nunique()
print("ed_id with more than one name:", list(names_per_id[names_per_id > 1].index))
print("name with more than one ed_id:", list(ids_per_name[ids_per_name > 1].index))

expected = {
    1: "promotion_created",
    3: "application_web_submit",
    12: "application_web_approved",
    13: "application_web_declined",
    14: "application_web_pending",
    15: "application_phone_approved",
    16: "application_phone_declined",
    17: "application_phone_pending",
    7: "place_order_web",
    18: "place_order_phone",
    28: "order_shipped",
}

for ed_id, name in expected.items():
    names_found = sorted(id_name[id_name["ed_id"] == ed_id]["event_name"].dropna().unique())
    if names_found != [name]:
        raise SystemExit(f"ed_id {ed_id} has names {names_found} in the data, expected only {name}")
print("event ids used in this script match the data")

other = id_name[id_name["event_name"].str.contains("application|order", na=False)]
other = other[~other["ed_id"].isin(list(expected.keys()))]
print("other application/order events (not used):")
print(other)

dictionary = pd.read_csv(dictionary_file, encoding="utf-8-sig")
dictionary = dictionary.rename(columns={"event_definition_id": "ed_id",
                                        "event_name": "dictionary_name"})
check = pd.merge(id_name, dictionary, on="ed_id", how="outer")
check["in_data"] = check["event_name"].notna()
check["in_dictionary"] = check["dictionary_name"].notna()

clean_name = check["event_name"].str.replace("(", "", regex=False)
clean_name = clean_name.str.replace(")", "", regex=False)
clean_name = clean_name.str.replace("-", "_", regex=False)
check["name_matches"] = clean_name == check["dictionary_name"]
check = check.sort_values("ed_id")
print(check)
check.to_csv(os.path.join(out, "04_dictionary_check.csv"), index=False)

print("\n2. Duplicates")

con.execute("""
    CREATE TABLE exact_dup AS
    SELECT customer_id, account_id, ed_id, event_name, ts, step, count(*) AS n
    FROM raw
    GROUP BY customer_id, account_id, ed_id, event_name, ts, step
    HAVING count(*) > 1
""")
exact_groups, exact_extra = con.execute(
    "SELECT count(*), coalesce(sum(n - 1), 0) FROM exact_dup").fetchone()


con.execute("CREATE TABLE ev AS SELECT DISTINCT * FROM raw")

con.execute("""
    CREATE TABLE step_dup AS
    SELECT customer_id, account_id, ed_id, event_name, ts, count(*) AS n
    FROM ev
    GROUP BY customer_id, account_id, ed_id, event_name, ts
    HAVING count(*) > 1
""")
step_groups, step_extra = con.execute(
    "SELECT count(*), coalesce(sum(n - 1), 0) FROM step_dup").fetchone()

rows_before = con.execute("SELECT count(*) FROM raw").fetchone()[0]
rows_after = con.execute("SELECT count(*) FROM ev").fetchone()[0]

duplicates = pd.DataFrame({
    "type": ["exact duplicate", "same except step"],
    "groups": [exact_groups, step_groups],
    "extra_rows": [exact_extra, step_extra],
})
print(duplicates)
print("rows before cleaning:", rows_before, " rows after:", rows_after)
duplicates.to_csv(os.path.join(out, "05_duplicates.csv"), index=False)
pd.DataFrame({"rows_before": [rows_before], "rows_after": [rows_after]}).to_csv(
    os.path.join(out, "06_rows_before_after.csv"), index=False)


con.execute("""
    CREATE TABLE step_dup_sample AS
    SELECT * FROM step_dup
    ORDER BY customer_id, account_id, ed_id, event_name, ts
    LIMIT 10
""")
examples = con.execute("""
    SELECT ev.customer_id, ev.account_id, ev.ed_id, ev.event_name, ev.ts, ev.step
    FROM ev
    JOIN step_dup_sample s
      ON ev.customer_id = s.customer_id AND ev.account_id = s.account_id
     AND ev.ed_id = s.ed_id AND ev.event_name = s.event_name AND ev.ts = s.ts
    ORDER BY ev.customer_id, ev.ts, ev.step
""").df()
print(examples)
examples.to_csv(os.path.join(out, "07_step_duplicate_examples.csv"), index=False)

print("\n3. Journey unit")

con.execute("""
    CREATE TABLE j AS
    SELECT customer_id, account_id,
           min(ts) AS t_start,
           max(ts) AS t_last,
           count(*) AS n_rows,
           count(DISTINCT ts) FILTER (WHERE ed_id = 3) AS n_web_application_submit_timestamps,
           count(DISTINCT ts) FILTER (WHERE ed_id IN (3, 12, 13, 14, 15, 16, 17)) AS n_application_related_timestamps,
           count(DISTINCT ts) FILTER (WHERE ed_id IN (7, 18)) AS n_orders,
           count(DISTINCT ts) FILTER (WHERE ed_id = 28) AS n_shipments,
           min(ts) FILTER (WHERE ed_id IN (3, 12, 13, 14, 15, 16, 17)) AS t_app,
           max(ts) FILTER (WHERE ed_id IN (3, 12, 13, 14, 15, 16, 17)) AS t_app_last,
           min(ts) FILTER (WHERE ed_id IN (7, 18)) AS t_order,
           max(ts) FILTER (WHERE ed_id IN (7, 18)) AS t_order_last,
           min(ts) FILTER (WHERE ed_id = 28) AS t_ship,
           max(ts) FILTER (WHERE ed_id = 28) AS t_ship_last,
           min(ts) FILTER (WHERE ed_id = 1) AS t_promo
    FROM ev
    GROUP BY customer_id, account_id
""")

con.execute("""
    CREATE TABLE cust AS
    SELECT customer_id, count(*) AS n_accounts
    FROM j
    GROUP BY customer_id
""")
accounts_per_customer = con.execute("""
    SELECT n_accounts, count(*) AS n_customers
    FROM cust
    GROUP BY n_accounts
    ORDER BY n_accounts
""").df()
accounts_per_customer["share"] = accounts_per_customer["n_customers"] / accounts_per_customer["n_customers"].sum()
print(accounts_per_customer)
accounts_per_customer.to_csv(os.path.join(out, "08_accounts_per_customer.csv"), index=False)

con.execute("""
    CREATE TABLE acct AS
    SELECT account_id, count(*) AS n_customers
    FROM j
    GROUP BY account_id
""")
customers_per_account = con.execute("""
    SELECT n_customers, count(*) AS n_accounts
    FROM acct
    GROUP BY n_customers
    ORDER BY n_customers
""").df()
customers_per_account["share"] = customers_per_account["n_accounts"] / customers_per_account["n_accounts"].sum()
print(customers_per_account)
customers_per_account.to_csv(os.path.join(out, "09_customers_per_account.csv"), index=False)

repeated = con.execute("""
    SELECT count(*) AS n_journeys,
           count_if(n_web_application_submit_timestamps >= 2) AS two_or_more_web_application_submit_timestamps,
           count_if(n_application_related_timestamps >= 2) AS two_or_more_application_related_timestamps,
           count_if(n_orders >= 2) AS two_or_more_orders,
           count_if(n_shipments >= 2) AS two_or_more_shipments,
           count_if(t_app_last > t_ship) AS application_after_first_shipment,
           count_if(t_order_last > t_ship) AS order_after_first_shipment
    FROM j
""").df()
print(repeated.T)
repeated.to_csv(os.path.join(out, "10_repeated_steps.csv"), index=False)

single_vs_multi = con.execute("""
    SELECT cust.n_accounts > 1 AS several_accounts,
           count(*) AS n_journeys,
           median(j.n_rows) AS median_rows,
           avg(CASE WHEN j.t_ship IS NOT NULL THEN 1 ELSE 0 END) AS share_shipped
    FROM j
    JOIN cust ON j.customer_id = cust.customer_id
    GROUP BY several_accounts
    ORDER BY several_accounts
""").df()
print(single_vs_multi)
single_vs_multi.to_csv(os.path.join(out, "11_single_vs_multi_account.csv"), index=False)

print("\n4. Outcome status")

cutoff = con.execute("SELECT max(ts) FROM ev").fetchone()[0]
print("cut-off (max ts):", cutoff)

con.execute("""
    CREATE TABLE status AS
    SELECT customer_id, account_id, t_start, t_last,
           (epoch($cutoff) - epoch(t_last)) / 86400 AS silent_days,
           CASE
               WHEN t_ship_last = t_last THEN 'success'
               WHEN t_ship IS NOT NULL THEN 'shipped, then more events'
               WHEN $cutoff - t_last >= INTERVAL 60 DAY THEN 'failure'
               ELSE 'ongoing'
           END AS status
    FROM j
""", {"cutoff": cutoff})

ever_shipped = con.execute("SELECT count(*) FROM j WHERE t_ship IS NOT NULL").fetchone()[0]
ends_with_shipment = con.execute("SELECT count(*) FROM j WHERE t_ship_last = t_last").fetchone()[0]
events_after_shipment = con.execute("SELECT count(*) FROM j WHERE t_ship_last < t_last").fetchone()[0]
success_check = pd.DataFrame({
    "ever_shipped": [ever_shipped],
    "last_timestamp_has_shipment": [ends_with_shipment],
    "events_after_last_shipment": [events_after_shipment],
})
print(success_check.T)
if ever_shipped == ends_with_shipment:
    print("the two success definitions give the same journeys")
else:
    print("WARNING: the two success definitions differ by", ever_shipped - ends_with_shipment,
          "journeys; see 12b before choosing one")
success_check.to_csv(os.path.join(out, "12a_success_definitions.csv"), index=False)

after_shipment = con.execute("""
    SELECT e.event_name,
           count(*) AS n_events,
           count(DISTINCT (e.customer_id, e.account_id)) AS n_journeys
    FROM ev e
    JOIN j ON e.customer_id = j.customer_id AND e.account_id = j.account_id
    WHERE e.ts > j.t_ship_last
    GROUP BY e.event_name
    ORDER BY n_journeys DESC, 1
""").df()
print(after_shipment)
after_shipment.to_csv(os.path.join(out, "12b_events_after_last_shipment.csv"), index=False)

status_counts = con.execute("""
    SELECT status, count(*) AS n_journeys
    FROM status
    GROUP BY status
    ORDER BY n_journeys DESC, 1
""").df()
status_counts["share"] = status_counts["n_journeys"] / status_counts["n_journeys"].sum()
print(status_counts)
status_counts.to_csv(os.path.join(out, "12_outcome_status.csv"), index=False)

ongoing = con.execute("""
    SELECT count(*) AS n_ongoing,
           min(t_start) AS earliest_start,
           median(t_start) AS median_start,
           median(t_last) AS median_last_activity,
           quantile_cont(silent_days, 0.25) AS silent_days_q25,
           median(silent_days) AS silent_days_median,
           quantile_cont(silent_days, 0.75) AS silent_days_q75
    FROM status
    WHERE status = 'ongoing'
""").df()
print(ongoing.T)
ongoing.to_csv(os.path.join(out, "13_ongoing_summary.csv"), index=False)

ongoing_by_month = con.execute("""
    SELECT date_trunc('month', t_start) AS start_month,
           count(*) AS n_started,
           count_if(status = 'ongoing') AS n_ongoing
    FROM status
    GROUP BY start_month
    ORDER BY start_month
""").df()
ongoing_by_month["share_ongoing"] = ongoing_by_month["n_ongoing"] / ongoing_by_month["n_started"]
print(ongoing_by_month)
ongoing_by_month.to_csv(os.path.join(out, "14_ongoing_by_start_month.csv"), index=False)


print("\n5. Long silences")

con.execute("CREATE TABLE times AS SELECT DISTINCT customer_id, account_id, ts FROM ev")

con.execute("""
    CREATE TABLE gaps AS
    SELECT customer_id, account_id,
           lag(ts) OVER (PARTITION BY customer_id, account_id ORDER BY ts) AS gap_start,
           ts AS gap_end
    FROM times
""")

con.execute("""
    CREATE TABLE long_gaps AS
    SELECT g.customer_id, g.account_id, g.gap_start, g.gap_end,
           (epoch(g.gap_end) - epoch(g.gap_start)) / 86400 AS gap_days
    FROM gaps g
    JOIN j ON g.customer_id = j.customer_id AND g.account_id = j.account_id
    WHERE g.gap_end - g.gap_start >= INTERVAL 60 DAY
      AND (j.t_ship IS NULL OR g.gap_start < j.t_ship)
""")

con.execute("CREATE TABLE resumed AS SELECT DISTINCT customer_id, account_id FROM long_gaps")

n_journeys = con.execute("SELECT count(*) FROM j").fetchone()[0]
n_shipped = con.execute("SELECT count(*) FROM j WHERE t_ship IS NOT NULL").fetchone()[0]
n_resumed = con.execute("SELECT count(*) FROM resumed").fetchone()[0]
n_resumed_shipped = con.execute("""
    SELECT count(*)
    FROM resumed r
    JOIN j ON r.customer_id = j.customer_id AND r.account_id = j.account_id
    WHERE j.t_ship IS NOT NULL
""").fetchone()[0]


share_of_resumed = None
if n_resumed > 0:
    share_of_resumed = n_resumed_shipped / n_resumed
share_of_all_shipped = None
if n_shipped > 0:
    share_of_all_shipped = n_resumed_shipped / n_shipped

resumed_table = pd.DataFrame({
    "n_journeys": [n_journeys],
    "resumed_after_60_day_silence": [n_resumed],
    "share_of_journeys": [n_resumed / n_journeys],
    "resumed_and_later_shipped": [n_resumed_shipped],
    "resumed_not_shipped": [n_resumed - n_resumed_shipped],
    "share_of_resumed_shipped": [share_of_resumed],
    "share_of_all_shipped": [share_of_all_shipped],
})
print(resumed_table.T)
resumed_table.to_csv(os.path.join(out, "15_resumed_after_long_silence.csv"), index=False)

gap_lengths = con.execute("""
    SELECT count(*) AS n_long_gaps,
           quantile_cont(gap_days, 0.25) AS q25,
           median(gap_days) AS median,
           quantile_cont(gap_days, 0.75) AS q75,
           quantile_cont(gap_days, 0.9) AS q90
    FROM long_gaps
""").df()
print(gap_lengths)
gap_lengths.to_csv(os.path.join(out, "16_long_gap_lengths.csv"), index=False)

print("\n6. Promotion waves")

con.execute("CREATE TABLE promos AS SELECT DISTINCT customer_id, account_id, ts FROM ev WHERE ed_id = 1")

daily = con.execute("""
    SELECT ts::DATE AS day,
           count(*) AS n_unique_journey_promotion_timestamps,
           count(DISTINCT (customer_id, account_id)) AS n_journeys
    FROM promos
    GROUP BY day
    ORDER BY day
""").df()
daily.to_csv(os.path.join(out, "17_daily_promotions.csv"), index=False)

top_days = daily.sort_values("n_journeys", ascending=False).head(3)
print(top_days)
wave_days = sorted(top_days["day"].astype(str).tolist())
print("candidate wave days:", wave_days)

plt.figure(figsize=(10, 4))
plt.plot(pd.to_datetime(daily["day"]), daily["n_journeys"], linewidth=0.6)
for day in wave_days:
    plt.axvline(pd.to_datetime(day), color="red", linestyle="--", linewidth=0.8)
plt.yscale("log")
plt.xlabel("Date (UTC)")
plt.ylabel("Journeys receiving a promotion (log)")
plt.title("Daily promotions (red = candidate waves)")
plt.tight_layout()
plt.savefig(os.path.join(out, "daily_promotions.png"), dpi=150)
plt.close()

hourly_list = []
for day in wave_days:
    h = con.execute(f"""
        SELECT hour(ts) AS hour_utc, count(DISTINCT (customer_id, account_id)) AS n_journeys
        FROM promos
        WHERE ts::DATE = DATE '{day}'
        GROUP BY hour_utc
        ORDER BY hour_utc
    """).df()
    h["day"] = day
    hourly_list.append(h)
hourly = pd.concat(hourly_list)
print(hourly)
hourly.to_csv(os.path.join(out, "18_wave_hourly.csv"), index=False)

plt.figure(figsize=(12, 3.5))
for i in range(len(wave_days)):
    h = hourly[hourly["day"] == wave_days[i]]
    plt.subplot(1, len(wave_days), i + 1)
    plt.bar(h["hour_utc"], h["n_journeys"])
    plt.title(wave_days[i])
    plt.xlabel("Hour (UTC)")
plt.tight_layout()
plt.savefig(os.path.join(out, "wave_hourly.png"), dpi=150)
plt.close()


hourly["day_max"] = hourly.groupby("day")["n_journeys"].transform("max")
busy = hourly[hourly["n_journeys"] >= 0.1 * hourly["day_max"]]
busy = busy.sort_values(["day", "hour_utc"]).copy()

busy["new_wave"] = (busy["day"] != busy["day"].shift()) | (busy["hour_utc"] != busy["hour_utc"].shift() + 1)
busy["wave_id"] = busy["new_wave"].cumsum()
wave_times = busy.groupby("wave_id").agg(
    day=("day", "first"),
    start_hour=("hour_utc", "min"),
    last_hour=("hour_utc", "max"),
    sum_hourly_journey_counts=("n_journeys", "sum"),
).reset_index()
wave_times["end_hour"] = wave_times["last_hour"] + 1
waves_per_day = wave_times.groupby("day")["wave_id"].count()
wave_times["waves_on_this_day"] = wave_times["day"].map(waves_per_day)
print("days with more than one wave (look at wave_hourly.png):",
      list(waves_per_day[waves_per_day > 1].index))


minute_list = []
start_rows = []
for i in range(len(wave_times)):
    day = wave_times["day"][i]
    hour_start = pd.Timestamp(day + " 00:00:00+00:00") + pd.Timedelta(hours=int(wave_times["start_hour"][i]))
    hour_end = pd.Timestamp(day + " 00:00:00+00:00") + pd.Timedelta(hours=int(wave_times["end_hour"][i]))

    m = con.execute("""
        SELECT date_trunc('minute', ts) AS minute_utc,
               count(DISTINCT (customer_id, account_id)) AS n_journeys
        FROM promos
        WHERE ts >= $t0 AND ts < $t1
        GROUP BY minute_utc
        ORDER BY minute_utc
    """, {"t0": hour_start, "t1": hour_end}).df()
    m["wave_id"] = wave_times["wave_id"][i]
    minute_list.append(m)
    busy_minutes = m[m["n_journeys"] >= 100]

    n_unique = con.execute("""
        SELECT count(DISTINCT (customer_id, account_id))
        FROM promos
        WHERE ts >= $t0 AND ts < $t1
    """, {"t0": hour_start, "t1": hour_end}).fetchone()[0]

    first_busy_minute = None
    last_busy_minute = None
    if len(busy_minutes) > 0:
        first_busy_minute = busy_minutes["minute_utc"].min()
        last_busy_minute = busy_minutes["minute_utc"].max()
    else:
        print("wave", wave_times["wave_id"][i], "has no minute with 100 journeys: only hour windows are used")

    start_rows.append({
        "wave_id": wave_times["wave_id"][i],
        "hour_start_utc": hour_start,
        "hour_end_utc": hour_end,
        "reached_minute_threshold": len(busy_minutes) > 0,
        "first_busy_minute": first_busy_minute,
        "last_busy_minute": last_busy_minute,
        "n_unique_journeys_in_wave_hours": n_unique,
    })

wave_minutes = pd.concat(minute_list)
wave_minutes.to_csv(os.path.join(out, "18b_wave_minutes.csv"), index=False)
wave_times = pd.merge(wave_times, pd.DataFrame(start_rows), on="wave_id")
print(wave_times)
wave_times.to_csv(os.path.join(out, "18a_wave_start_end.csv"), index=False)

settings = []
for day in wave_days:
    t0 = pd.Timestamp(day + " 00:00:00+00:00")
    t1 = t0 + pd.Timedelta(hours=24)
    settings.append((day, "whole day", t0, t1, 30))
    settings.append((day, "whole day", t0, t1, 60))
for i in range(len(wave_times)):
    day = wave_times["day"][i]
    label = " " + str(wave_times["wave_id"][i])
    hour_start = wave_times["hour_start_utc"][i]
    hour_end = wave_times["hour_end_utc"][i]
    settings.append((day, "wave hours" + label, hour_start, hour_end, 30))
    settings.append((day, "wave hours" + label, hour_start, hour_end, 60))
    if pd.notna(wave_times["first_busy_minute"][i]):
        minute_start = wave_times["first_busy_minute"][i]
        minute_end = wave_times["last_busy_minute"][i] + pd.Timedelta(minutes=1)
        settings.append((day, "minute-aligned start" + label, minute_start, hour_end, 30))
        settings.append((day, "minute-aligned start" + label, minute_start, hour_end, 60))
        settings.append((day, "core minutes" + label, minute_start, minute_end, 30))
        settings.append((day, "core minutes" + label, minute_start, minute_end, 60))

coverage_rows = []
for day, version, t0, t1, k in settings:
    con.execute(f"""
        CREATE OR REPLACE TABLE pool AS
        SELECT DISTINCT e.customer_id, e.account_id
        FROM ev e
        JOIN j ON e.customer_id = j.customer_id AND e.account_id = j.account_id
        WHERE e.ts > $t0 - INTERVAL {k} DAY
          AND e.ts < $t0
          AND (j.t_ship IS NULL OR j.t_ship >= $t0)
    """, {"t0": t0})

    con.execute("""
        CREATE OR REPLACE TABLE promoted AS
        SELECT customer_id, account_id, min(ts) AS t_promo
        FROM promos
        WHERE ts >= $t0 AND ts < $t1
        GROUP BY customer_id, account_id
    """, {"t0": t0, "t1": t1})

    denominator = con.execute("SELECT count(*) FROM pool").fetchone()[0]
    numerator = con.execute("""
        SELECT count(*)
        FROM pool p
        JOIN promoted q ON p.customer_id = q.customer_id AND p.account_id = q.account_id
    """).fetchone()[0]
    n_promoted = con.execute("SELECT count(*) FROM promoted").fetchone()[0]
    n_first_seen = con.execute("""
        SELECT count(*)
        FROM promoted q
        JOIN j ON q.customer_id = j.customer_id AND q.account_id = j.account_id
        WHERE j.t_start = q.t_promo
    """).fetchone()[0]

    coverage_value = None
    if denominator > 0:
        coverage_value = numerator / denominator

    coverage_rows.append({
        "wave_day": day,
        "version": version,
        "window_start_utc": t0,
        "window_end_utc": t1,
        "active_in_last_days": k,
        "denominator": denominator,
        "numerator": numerator,
        "log_pool_coverage": coverage_value,
        "promoted_in_window": n_promoted,
        "promoted_not_in_denominator": n_promoted - numerator,
        "first_event_is_this_promotion": n_first_seen,
    })

coverage = pd.DataFrame(coverage_rows)
print(coverage)
coverage.to_csv(os.path.join(out, "19_wave_coverage.csv"), index=False)


reason_list = []
for i in range(len(wave_times)):
    t0 = wave_times["hour_start_utc"][i]
    if pd.notna(wave_times["first_busy_minute"][i]):
        t0 = wave_times["first_busy_minute"][i]
    t1 = wave_times["hour_end_utc"][i]

    con.execute("""
        CREATE OR REPLACE TABLE promoted AS
        SELECT DISTINCT customer_id, account_id
        FROM promos
        WHERE ts >= $t0 AND ts < $t1
    """, {"t0": t0, "t1": t1})

    # last event before the wave, for the promoted journeys only
    con.execute("""
        CREATE OR REPLACE TABLE last_before AS
        SELECT e.customer_id, e.account_id, max(e.ts) AS t_last_before
        FROM ev e
        JOIN promoted q ON e.customer_id = q.customer_id AND e.account_id = q.account_id
        WHERE e.ts < $t0
        GROUP BY e.customer_id, e.account_id
    """, {"t0": t0})

    r = con.execute("""
        SELECT CASE
                   WHEN j.t_ship < $t0 THEN '1 shipped before the wave'
                   WHEN b.t_last_before IS NULL THEN '3 no event before the wave'
                   WHEN b.t_last_before <= $t0 - INTERVAL 60 DAY THEN '2 last event 60+ days before the wave'
                   ELSE '0 in the 60-day log pool'
               END AS reason,
               count(*) AS n_journeys
        FROM promoted q
        JOIN j ON q.customer_id = j.customer_id AND q.account_id = j.account_id
        LEFT JOIN last_before b ON q.customer_id = b.customer_id AND q.account_id = b.account_id
        GROUP BY reason
        ORDER BY reason
    """, {"t0": t0}).df()
    r["wave_id"] = wave_times["wave_id"][i]
    r["wave_day"] = wave_times["day"][i]
    r["window_start_utc"] = t0
    r["window_end_utc"] = t1
    total = r["n_journeys"].sum()
    if total > 0:
        r["share_of_promoted"] = r["n_journeys"] / total
    else:
        r["share_of_promoted"] = pd.NA
    reason_list.append(r)

reasons = pd.concat(reason_list)
print(reasons)
reasons.to_csv(os.path.join(out, "19a_promoted_outside_pool_reasons.csv"), index=False)


print("\n7. Stage at promotion")

con.execute("""
    CREATE TABLE milestone_times AS
    SELECT DISTINCT customer_id, account_id, ts
    FROM ev
    WHERE ed_id IN (3, 12, 13, 14, 15, 16, 17, 7, 18, 28)
""")

stage_first = con.execute("""
    SELECT CASE
               WHEN m.ts IS NOT NULL THEN '0 same time as a milestone'
               WHEN j.t_ship < j.t_promo THEN '4 shipped'
               WHEN j.t_order < j.t_promo THEN '3 ordered, not shipped'
               WHEN j.t_app < j.t_promo THEN '2 application event seen, no order'
               ELSE '1 no application event seen'
           END AS stage,
           count(*) AS n
    FROM j
    LEFT JOIN milestone_times m
      ON j.customer_id = m.customer_id AND j.account_id = m.account_id AND j.t_promo = m.ts
    WHERE j.t_promo IS NOT NULL
    GROUP BY stage
    ORDER BY stage
""").df()
stage_first["share"] = stage_first["n"] / stage_first["n"].sum()
stage_first["scope"] = "first promotion"

stage_all = con.execute("""
    SELECT CASE
               WHEN m.ts IS NOT NULL THEN '0 same time as a milestone'
               WHEN j.t_ship < p.ts THEN '4 shipped'
               WHEN j.t_order < p.ts THEN '3 ordered, not shipped'
               WHEN j.t_app < p.ts THEN '2 application event seen, no order'
               ELSE '1 no application event seen'
           END AS stage,
           count(*) AS n
    FROM promos p
    JOIN j ON p.customer_id = j.customer_id AND p.account_id = j.account_id
    LEFT JOIN milestone_times m
      ON p.customer_id = m.customer_id AND p.account_id = m.account_id AND p.ts = m.ts
    GROUP BY stage
    ORDER BY stage
""").df()
stage_all["share"] = stage_all["n"] / stage_all["n"].sum()
stage_all["scope"] = "unique promotion timestamps per journey"

stage_table = pd.concat([stage_first, stage_all])
print(stage_table)
stage_table.to_csv(os.path.join(out, "20_stage_at_promotion.csv"), index=False)

ref_dates = ["2021-04-01", "2021-07-01", "2021-10-01", "2022-01-01",
             "2022-04-01", "2022-07-01", "2022-10-01", "2023-01-01",
             "2023-04-01", "2023-07-01"]


big_days = pd.to_datetime(daily[daily["n_journeys"] >= 10 * daily["n_journeys"].median()]["day"])
candidate_waves = pd.to_datetime(pd.Series(wave_days))
print("number of big promotion days:", len(big_days))

cutoff_plain = pd.Timestamp(cutoff)
if cutoff_plain.tzinfo is None:
    cutoff_plain = cutoff_plain.tz_localize("UTC")
else:
    cutoff_plain = cutoff_plain.tz_convert("UTC")
cutoff_plain = cutoff_plain.tz_localize(None)

ref_list = []
for r in ref_dates:
    t = pd.Timestamp(r + " 00:00:00+00:00")

    con.execute("""
        CREATE OR REPLACE TABLE pool AS
        SELECT DISTINCT customer_id, account_id
        FROM ev
        WHERE ts > $t - INTERVAL 60 DAY AND ts < $t
    """, {"t": t})

    con.execute("""
        CREATE OR REPLACE TABLE promoted AS
        SELECT customer_id, account_id, min(ts) AS t_first_promo
        FROM promos
        WHERE ts >= $t AND ts < $t + INTERVAL 30 DAY
        GROUP BY customer_id, account_id
    """, {"t": t})

    df = con.execute("""
        SELECT CASE
                   WHEN j.t_order < $t THEN '3 ordered, not shipped'
                   WHEN j.t_app < $t THEN '2 application event seen, no order'
                   ELSE '1 no application event seen'
               END AS stage,
               count(*) AS n_in_pool,
               -- promoted = first promotion in the window comes before the first shipment
               count_if(q.t_first_promo IS NOT NULL AND (j.t_ship IS NULL OR q.t_first_promo < j.t_ship))
                   AS n_promoted_before_shipment,
               count_if(q.t_first_promo = j.t_ship) AS n_promotion_same_time_as_shipment,
               count_if(q.t_first_promo > j.t_ship) AS n_promotion_only_after_shipment,
               count_if(q.t_first_promo IS NULL) AS n_no_promotion
        FROM pool p
        JOIN j ON p.customer_id = j.customer_id AND p.account_id = j.account_id
        LEFT JOIN promoted q ON p.customer_id = q.customer_id AND p.account_id = q.account_id
        WHERE j.t_ship IS NULL OR j.t_ship >= $t
        GROUP BY stage
        ORDER BY stage
    """, {"t": t}).df()
    df["ref_date"] = r
    df["share_promoted_before_shipment"] = (df["n_promoted_before_shipment"] / df["n_in_pool"]).where(df["n_in_pool"] > 0)

    r_start = pd.Timestamp(r)
    r_end = r_start + pd.Timedelta(days=30)
    in_window = (big_days >= r_start) & (big_days < r_end)
    df["n_big_promotion_days_in_window"] = in_window.sum()
    in_window = (candidate_waves >= r_start) & (candidate_waves < r_end)
    df["contains_candidate_wave"] = in_window.any()

    observed_end = min(r_end, cutoff_plain)
    df["window_days_observed"] = (observed_end - r_start).total_seconds() / 86400
    df["window_cut_by_max_ts"] = r_end > cutoff_plain
    ref_list.append(df)

ref_table = pd.concat(ref_list)
print(ref_table)
ref_table.to_csv(os.path.join(out, "21_promoted_vs_not_by_ref_date.csv"), index=False)

everyday = ref_table[(ref_table["window_cut_by_max_ts"] == False)
                     & (ref_table["n_big_promotion_days_in_window"] == 0)
                     & (ref_table["contains_candidate_wave"] == False)]
print("windows used for everyday promotions:", sorted(everyday["ref_date"].unique()))
print(everyday)
everyday.to_csv(os.path.join(out, "21a_everyday_promotions_only.csv"), index=False)

print("\nAll results are in", out)

output_dir = Path(out)
report_path = output_dir / "EDA_Results_Summary.txt"

with report_path.open("w", encoding="utf-8") as report:
    report.write("STAT420 Exploratory Data Analysis Results\n")

    for csv_path in sorted(output_dir.glob("*.csv")):
        report.write(f"\n{'=' * 72}\n")
        report.write(f"{csv_path.name}\n")
        report.write(f"{'=' * 72}\n")
        report.write(csv_path.read_text(encoding="utf-8").rstrip() + "\n")

print(f"\nEDA summary saved to: {report_path}")