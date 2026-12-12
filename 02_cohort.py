import argparse
from pathlib import Path
import duckdb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

folder = Path(__file__).resolve().parent

parser = argparse.ArgumentParser()
parser.add_argument("--input", default=folder / "events.parquet")
args = parser.parse_args()

parquet_path = Path(args.input).expanduser()
out = folder / "cohort_output"

assert parquet_path.exists(), f"Input file not found: {parquet_path.resolve()}"
out.mkdir(exist_ok=True)
parquet_sql = str(parquet_path).replace("'", "''")

application_ids = "3, 12, 13, 14, 15, 16, 17"
order_ids = "7, 18"
action_ids = "2, 3, 4, 5, 6, 7, 8, 9, 11, 18, 19, 23, 24"

con = duckdb.connect()
con.execute("SET TimeZone = 'UTC'")

con.execute(f"""
    CREATE TABLE ev AS
    SELECT DISTINCT customer_id, account_id, ed_id, ts
    FROM read_parquet('{parquet_sql}')
""")
con.execute("""
    CREATE TABLE promos AS
    SELECT customer_id, account_id, ts
    FROM ev
    WHERE ed_id = 1
""")
con.execute(f"""
    CREATE TABLE milestones AS
    SELECT customer_id, account_id,
           min(ts) FILTER (ed_id IN ({application_ids})) AS t_app,
           min(ts) FILTER (ed_id IN ({order_ids})) AS t_order,
           min(ts) FILTER (ed_id = 28) AS t_ship
    FROM ev
    GROUP BY customer_id, account_id
""")

log_end = con.execute("SELECT max(ts) FROM ev").fetchone()[0]

busy_minute = 100
candidate_size = 15_000

minutes = con.execute("""
    SELECT date_trunc('minute', ts) AS minute_utc,
           count(DISTINCT (customer_id, account_id)) AS n_journeys
    FROM promos
    GROUP BY minute_utc
    ORDER BY minute_utc
""").df()

busy = minutes[minutes["n_journeys"] >= busy_minute].copy()
busy["segment_id"] = (busy["minute_utc"].diff() != pd.Timedelta(minutes=1)).cumsum()

segments = busy.groupby("segment_id", as_index=False).agg(
    start_utc=("minute_utc", "min"),
    last_minute_utc=("minute_utc", "max"),
    minutes=("minute_utc", "size"),
)
segments["end_utc"] = segments["last_minute_utc"] + pd.Timedelta(minutes=1)
con.register("segments_df", segments)

segment_sizes = con.execute("""
    SELECT s.segment_id, count(DISTINCT (p.customer_id, p.account_id)) AS n_journeys
    FROM promos p
    JOIN segments_df s ON p.ts >= s.start_utc AND p.ts < s.end_utc
    GROUP BY s.segment_id
""").df()
segments = segments.merge(segment_sizes, on="segment_id")
segments["day"] = segments["start_utc"].dt.strftime("%Y-%m-%d")
segments["is_candidate"] = segments["n_journeys"] >= candidate_size
segments = segments[
    [
        "segment_id",
        "day",
        "start_utc",
        "end_utc",
        "minutes",
        "n_journeys",
        "is_candidate",
    ]
]
segments.to_csv(out / "01_busy_segments.csv", index=False)

print("busy segments:", len(segments))
print("candidate waves:", segments["is_candidate"].sum())

wave = segments[(segments["day"] == "2021-05-18") & segments["is_candidate"]]
assert len(wave) == 1, "expected one candidate wave on 2021-05-18"

t0 = wave["start_utc"].iloc[0]
wave_end = wave["end_utc"].iloc[0]
assert t0 == pd.Timestamp("2021-05-18 07:00:00+00:00"), f"the wave starts at {t0}"

wave_minutes = minutes[
    (minutes["minute_utc"] >= t0 - pd.Timedelta(minutes=15))
    & (minutes["minute_utc"] < t0 + pd.Timedelta(minutes=30))
].copy()
wave_minutes["in_wave"] = (wave_minutes["minute_utc"] >= t0) & (
    wave_minutes["minute_utc"] < wave_end
)
wave_minutes.to_csv(out / "02_wave_minutes.csv", index=False)
print("\nThe promotion wave of 2021-05-18.")
print(wave.to_string(index=False))

offset = (wave_minutes["minute_utc"] - t0).dt.total_seconds() / 60
length = (wave_end - t0).total_seconds() / 60

fig, ax = plt.subplots(figsize=(8, 4))
ax.bar(offset, wave_minutes["n_journeys"], width=0.9, align="edge", color="#215f9e")
ax.axvline(0, color="#c0392b", linestyle="--", linewidth=1, label="t0 = 07:00 UTC")
ax.axvline(
    length,
    color="black",
    linestyle=":",
    linewidth=1,
    label=f"wave_end = {wave_end:%H:%M} UTC",
)
ax.set(
    xlim=(-15, 30),
    xlabel="Minutes from 2021-05-18 07:00 UTC",
    ylabel="Journeys receiving a promotion",
)
ax.legend()
fig.tight_layout()
fig.savefig(out / "02_wave_minutes.png", dpi=150)
plt.close(fig)

waves = segments[segments["is_candidate"]].reset_index(drop=True)
smaller = segments[~segments["is_candidate"]]
waves["days_to_next_candidate"] = (
    waves["start_utc"].shift(-1) - waves["start_utc"]
).dt.total_seconds() / 86400
waves["no_candidate_wave_in_next_30_days"] = ~(waves["days_to_next_candidate"] < 30)
waves["has_full_30d_log_coverage"] = waves["start_utc"] + pd.Timedelta(
    days=30
) <= pd.Timestamp(log_end)

rows = []
for segment_id, start, end in zip(
    waves["segment_id"], waves["start_utc"], waves["end_utc"]
):
    con.execute(
        """
        CREATE OR REPLACE TABLE wave_active AS
        SELECT DISTINCT customer_id, account_id
        FROM ev
        WHERE ts > $start - INTERVAL 60 DAY AND ts < $start
    """,
        {"start": start},
    )
    con.execute(
        """
        CREATE OR REPLACE TABLE wave_promoted AS
        SELECT DISTINCT customer_id, account_id
        FROM promos
        WHERE ts >= $start AND ts < $end
    """,
        {"start": start, "end": end},
    )
    row = con.execute(
        """
        SELECT count_if(s.t_order IS NULL OR s.t_order >= $start) AS n_no_order,
               count_if((s.t_order IS NULL OR s.t_order >= $start)
                        AND p.customer_id IS NOT NULL) AS promoted_no_order,
               count_if(s.t_order < $start) AS n_ordered,
               count_if(s.t_order < $start
                        AND p.customer_id IS NOT NULL) AS promoted_ordered
        FROM wave_active w
        JOIN milestones s
          ON w.customer_id = s.customer_id AND w.account_id = s.account_id
        LEFT JOIN wave_promoted p
          ON w.customer_id = p.customer_id AND w.account_id = p.account_id
        WHERE s.t_app < $start AND (s.t_ship IS NULL OR s.t_ship >= $start)
    """,
        {"start": start},
    ).df()
    later = smaller[
        (smaller["start_utc"] >= end)
        & (smaller["start_utc"] < start + pd.Timedelta(days=30))
    ]
    row["segment_id"] = segment_id
    row["journeys_promoted_after_wave_within_30_days"] = con.execute(
        """
        SELECT count(DISTINCT (customer_id, account_id))
        FROM promos
        WHERE ts >= $end AND ts < $start + INTERVAL 30 DAY
    """,
        {"start": start, "end": end},
    ).fetchone()[0]
    row["smaller_segments_in_next_30_days"] = len(later)
    row["largest_smaller_segment"] = later["n_journeys"].max() if len(later) else 0
    rows.append(row)

waves = waves.merge(pd.concat(rows, ignore_index=True), on="segment_id")
waves["share_promoted_no_order"] = waves["promoted_no_order"] / waves["n_no_order"]
waves["share_promoted_ordered"] = waves["promoted_ordered"] / waves["n_ordered"]
waves = waves.drop(columns="is_candidate")
waves.to_csv(out / "03_candidate_waves.csv", index=False)
print("\nAll candidate waves, screened with the same rule.")
print(
    waves[
        [
            "start_utc",
            "minutes",
            "n_journeys",
            "days_to_next_candidate",
            "no_candidate_wave_in_next_30_days",
            "has_full_30d_log_coverage",
            "smaller_segments_in_next_30_days",
            "largest_smaller_segment",
            "journeys_promoted_after_wave_within_30_days",
            "share_promoted_no_order",
            "share_promoted_ordered",
        ]
    ].to_string(index=False)
)

con.execute(
    """
    CREATE TABLE history AS
    SELECT * FROM ev WHERE ts < $t0
""",
    {"t0": t0},
)
con.execute(f"""
    CREATE TABLE before_t0 AS
    SELECT customer_id, account_id,
           max(ts) AS t_last,
           count_if(ed_id IN ({application_ids})) AS n_app,
           count_if(ed_id IN ({order_ids})) AS n_order,
           count_if(ed_id = 28) AS n_ship
    FROM history
    GROUP BY customer_id, account_id
""")

entry = con.execute(
    """
    SELECT count(*) AS any_event_before_t0,
           count_if(n_app > 0) AS and_application_event,
           count_if(n_app > 0
                    AND t_last > $t0 - INTERVAL 60 DAY) AS and_event_in_last_60_days,
           count_if(n_app > 0
                    AND t_last > $t0 - INTERVAL 60 DAY
                    AND n_ship = 0) AS and_not_shipped
    FROM before_t0
""",
    {"t0": t0},
).df()
entry = entry.astype(int).T.reset_index()
entry.columns = ["entry_rule", "n_journeys"]
entry.to_csv(out / "04_entry_rules.csv", index=False)
print("\nJourneys left after each entry rule.")
print(entry.to_string(index=False))

con.execute(
    """
    CREATE TABLE cohort AS
    SELECT customer_id, account_id,
           CASE WHEN n_order > 0 THEN 'ordered, not shipped'
                ELSE 'application, no order' END AS stage
    FROM before_t0
    WHERE n_app > 0 AND t_last > $t0 - INTERVAL 60 DAY AND n_ship = 0
""",
    {"t0": t0},
)
con.execute(
    """
    CREATE TABLE wave_promo AS
    SELECT customer_id, account_id, min(ts) AS first_wave_promotion_ts
    FROM promos
    WHERE ts >= $t0 AND ts < $wave_end
    GROUP BY customer_id, account_id
""",
    {"t0": t0, "wave_end": wave_end},
)
con.execute(
    """
    CREATE TABLE cohort_xy AS
    SELECT c.customer_id, c.account_id, c.stage,
           (w.first_wave_promotion_ts IS NOT NULL)::INT AS x,
           w.first_wave_promotion_ts,
           s.t_ship AS first_shipped_ts,
           coalesce(s.t_ship >= $t0
                    AND s.t_ship < $t0 + INTERVAL 30 DAY, false)::INT AS y30
    FROM cohort c
    JOIN milestones s
      ON c.customer_id = s.customer_id AND c.account_id = s.account_id
    LEFT JOIN wave_promo w
      ON c.customer_id = w.customer_id AND c.account_id = w.account_id
""",
    {"t0": t0},
)

n_rows, n_keys = con.execute("""
    SELECT count(*), count(DISTINCT (customer_id, account_id)) FROM cohort_xy
""").fetchone()
assert n_rows == n_keys, "some journeys have more than one row"

counts = con.execute("""
    SELECT stage,
           count(*) AS n,
           sum(x)::BIGINT AS n_promoted,
           (count(*) - sum(x))::BIGINT AS n_not_promoted,
           avg(x) AS share_promoted
    FROM cohort_xy
    GROUP BY stage
    ORDER BY stage
""").df()
counts.to_csv(out / "05_stage_by_promotion.csv", index=False)
print("\nPromoted and not promoted journeys in each stage.")
print(counts.to_string(index=False))

con.execute(
    f"""
    CREATE TABLE in_wave AS
    SELECT e.customer_id, e.account_id,
           min(e.ts) FILTER (e.ed_id IN ({action_ids})) AS first_action_ts,
           min(e.ts) FILTER (e.ed_id IN ({order_ids})) AS first_order_ts,
           max(e.ts) FILTER (e.ed_id IN ({action_ids})) AS last_action_ts,
           max((e.ed_id IN ({action_ids})
                AND e.ts = w.first_wave_promotion_ts)::INT) AS same_time_action,
           max((e.ed_id IN ({order_ids})
                AND e.ts = w.first_wave_promotion_ts)::INT) AS same_time_order
    FROM ev e
    LEFT JOIN wave_promo w
      ON e.customer_id = w.customer_id AND e.account_id = w.account_id
    WHERE e.ts >= $t0 AND e.ts < $wave_end
    GROUP BY e.customer_id, e.account_id
""",
    {"t0": t0, "wave_end": wave_end},
)

event_order = con.execute(
    """
    SELECT c.stage,
           count(*) AS n,
           count_if(x = 1) AS n_promoted,
           count_if(x = 1 AND first_shipped_ts < first_wave_promotion_ts)
               AS shipped_before_promotion,
           count_if(x = 1 AND first_shipped_ts = first_wave_promotion_ts)
               AS shipped_same_time_as_promotion,
           count_if(x = 1 AND first_shipped_ts > first_wave_promotion_ts
                    AND first_shipped_ts < $wave_end) AS promoted_then_shipped_in_wave,
           count_if(x = 0 AND first_shipped_ts < $wave_end)
               AS not_promoted_shipped_in_wave,
           count_if(x = 1 AND i.first_action_ts < first_wave_promotion_ts)
               AS customer_action_before_promotion_in_wave,
           count_if(x = 1 AND i.same_time_action = 1)
               AS customer_action_same_time_as_promotion,
           count_if(x = 1 AND i.last_action_ts > first_wave_promotion_ts)
               AS customer_action_after_promotion_in_wave,
           count_if(x = 1 AND i.first_order_ts < first_wave_promotion_ts)
               AS ordered_before_promotion_in_wave,
           count_if(x = 1 AND i.same_time_order = 1)
               AS ordered_same_time_as_promotion,
           count_if(x = 0 AND i.first_action_ts IS NOT NULL)
               AS not_promoted_customer_action_in_wave
    FROM cohort_xy c
    LEFT JOIN in_wave i
      ON c.customer_id = i.customer_id AND c.account_id = i.account_id
    GROUP BY c.stage
    ORDER BY c.stage
""",
    {"wave_end": wave_end},
).df()
event_order = event_order.set_index("stage").astype(int).T
event_order.to_csv(out / "06_event_order_in_wave.csv")
print("\nOrder of events inside the wave.")
print(event_order.to_string())

con.execute(
    f"""
    CREATE TABLE times_and_counts AS
    SELECT c.customer_id, c.account_id,
           min(h.ts) AS t_first,
           max(h.ts) AS t_event,
           max(h.ts) FILTER (h.ed_id IN ({action_ids})) AS t_action,
           max(h.ts) FILTER (h.ed_id = 1) AS t_promo,
           min(h.ts) FILTER (h.ed_id IN ({application_ids})) AS t_app,
           max(h.ts) FILTER (h.ed_id IN ({order_ids})) AS t_order,
           count_if(h.ed_id IN ({action_ids})
                    AND h.ts >= $t0 - INTERVAL 7 DAY) AS n_actions_7d,
           count_if(h.ed_id IN ({action_ids})
                    AND h.ts >= $t0 - INTERVAL 30 DAY) AS n_actions_30d,
           count_if(h.ed_id = 4) AS n_browse,
           count_if(h.ed_id = 11) AS n_add_to_cart,
           count_if(h.ed_id = 5) AS n_view_cart,
           count_if(h.ed_id = 6) AS n_checkout,
           count_if(h.ed_id = 1) AS n_promos,
           count_if(h.ed_id = 1 AND h.ts >= $t0 - INTERVAL 7 DAY) AS n_promos_7d,
           count_if(h.ed_id = 1 AND h.ts >= $t0 - INTERVAL 30 DAY) AS n_promos_30d,
           count_if(h.ed_id = 21) AS n_catalog_mail,
           count_if(h.ed_id = 2) AS n_campaign_click,
           count_if(h.ed_id = 24) AS n_email_click,
           max((h.ed_id = 12)::INT) AS web_approved,
           max((h.ed_id = 15)::INT) AS phone_approved,
           max((h.ed_id = 13)::INT) AS web_declined,
           max((h.ed_id = 22)::INT) AS third_party_preapplication,
           max((h.ed_id = 7)::INT) AS web_order,
           max((h.ed_id = 18)::INT) AS phone_order,
           max((h.ed_id = 8)::INT) AS downpayment_placed,
           max((h.ed_id = 27)::INT) AS downpayment_cleared,
           max((h.ed_id = 29)::INT) AS account_activated
    FROM cohort c
    JOIN history h
      ON c.customer_id = h.customer_id AND c.account_id = h.account_id
    GROUP BY c.customer_id, c.account_id
""",
    {"t0": t0},
)

may14 = segments[segments["day"] == "2021-05-14"]
assert len(may14) >= 1, "no busy minutes on 2021-05-14"
con.register("may14_df", may14)
con.execute("""
    CREATE TABLE may14_promo AS
    SELECT DISTINCT p.customer_id, p.account_id
    FROM promos p
    JOIN may14_df s ON p.ts >= s.start_utc AND p.ts < s.end_utc
""")
print("\nBusy segments on 2021-05-14:", len(may14))

con.execute("""
    CREATE TABLE customer_accounts AS
    SELECT customer_id, count(DISTINCT account_id) AS n_accounts_before_t0
    FROM history
    GROUP BY customer_id
""")

con.execute(
    """
    CREATE TABLE baseline AS
    SELECT c.customer_id, c.account_id, c.stage, c.x, c.y30,
           (epoch($t0) - epoch(t.t_first)) / 86400 AS days_since_first_event,
           (epoch($t0) - epoch(t.t_app)) / 86400 AS days_since_first_application,
           (epoch($t0) - epoch(t.t_event)) / 86400 AS days_since_last_event,
           (epoch($t0) - epoch(t.t_action)) / 86400 AS days_since_last_action,
           (t.t_action IS NULL)::INT AS never_action,
           coalesce(t.t_action > $t0 - INTERVAL 60 DAY, false)::INT AS has_action_60d,
           (epoch($t0) - epoch(t.t_order)) / 86400 AS days_since_last_order,
           (t.t_order IS NULL)::INT AS never_order,
           (epoch($t0) - epoch(t.t_promo)) / 86400 AS days_since_last_promo,
           (t.t_promo IS NULL)::INT AS never_promo,
           (p.customer_id IS NOT NULL)::INT AS promoted_2021_05_14,
           a.n_accounts_before_t0,
           t.* EXCLUDE (customer_id, account_id, t_first, t_event, t_action,
                        t_promo, t_app, t_order)
    FROM cohort_xy c
    JOIN times_and_counts t
      ON c.customer_id = t.customer_id AND c.account_id = t.account_id
    JOIN customer_accounts a ON c.customer_id = a.customer_id
    LEFT JOIN may14_promo p
      ON c.customer_id = p.customer_id AND c.account_id = p.account_id
    ORDER BY c.customer_id, c.account_id
""",
    {"t0": t0},
)

baseline_sql = str(out / "cohort_baseline.parquet").replace("'", "''")
followup_sql = str(out / "cohort_followup_times.parquet").replace("'", "''")
con.execute(f"""
    COPY (SELECT * FROM baseline ORDER BY customer_id, account_id)
    TO '{baseline_sql}' (FORMAT parquet)
""")
con.execute(f"""
    COPY (
        SELECT customer_id, account_id, first_wave_promotion_ts, first_shipped_ts
        FROM cohort_xy
        ORDER BY customer_id, account_id
    ) TO '{followup_sql}' (FORMAT parquet)
""")
dat = con.execute("SELECT * FROM baseline ORDER BY customer_id, account_id").df()
assert len(dat) == n_rows, "the baseline table lost or gained journeys"

dictionary = pd.DataFrame(
    [
        ["days_since_first_event", "any", "all history", "never missing"],
        [
            "days_since_first_application",
            application_ids,
            "all history",
            "never missing",
        ],
        ["days_since_last_event", "any", "all history", "never missing"],
        [
            "days_since_last_action",
            action_ids,
            "all history",
            "empty if never_action = 1",
        ],
        ["never_action", action_ids, "all history", "1 = never"],
        ["has_action_60d", action_ids, "last 60 days", "0 = none"],
        ["days_since_last_order", order_ids, "all history", "empty if never_order = 1"],
        ["never_order", order_ids, "all history", "1 = never; fixed by the stage"],
        ["days_since_last_promo", "1", "all history", "empty if never_promo = 1"],
        ["never_promo", "1", "all history", "1 = never"],
        ["promoted_2021_05_14", "1", "wave of 2021-05-14", "0 = not promoted"],
        ["n_accounts_before_t0", "any", "all history", "customer level, at least 1"],
        ["n_actions_7d", action_ids, "last 7 days", "0 = none"],
        ["n_actions_30d", action_ids, "last 30 days", "0 = none"],
        ["n_browse", "4", "all history", "0 = none"],
        ["n_add_to_cart", "11", "all history", "0 = none"],
        ["n_view_cart", "5", "all history", "0 = none"],
        ["n_checkout", "6", "all history", "0 = none"],
        ["n_promos", "1", "all history", "0 = none"],
        ["n_promos_7d", "1", "last 7 days", "0 = none"],
        ["n_promos_30d", "1", "last 30 days", "0 = none"],
        ["n_catalog_mail", "21", "all history", "0 = none"],
        ["n_campaign_click", "2", "all history", "0 = none"],
        ["n_email_click", "24", "all history", "0 = none"],
        ["web_approved", "12", "all history", "0 = not seen"],
        ["phone_approved", "15", "all history", "0 = not seen"],
        ["web_declined", "13", "all history", "0 = not seen"],
        ["third_party_preapplication", "22", "all history", "0 = not seen"],
        ["web_order", "7", "all history", "0 = not seen"],
        ["phone_order", "18", "all history", "0 = not seen"],
        ["downpayment_placed", "8", "all history", "0 = not seen"],
        ["downpayment_cleared", "27", "all history", "0 = not seen"],
        ["account_activated", "29", "all history", "0 = not seen"],
    ],
    columns=["variable", "event_ids", "window_before_t0", "missing_or_zero"],
)
dictionary["unit"] = np.select(
    [
        dictionary["variable"].str.startswith("days_since"),
        dictionary["variable"] == "n_accounts_before_t0",
        dictionary["variable"].str.startswith("n_"),
    ],
    ["days", "accounts", "event records, one per journey, event id and time"],
    default="0/1",
)
dictionary["determined_by"] = (
    dictionary["variable"]
    .map(
        {
            "never_action": "days_since_last_action is empty",
            "has_action_60d": "days_since_last_action < 60",
            "never_order": "stage; days_since_last_order is empty",
            "never_promo": "days_since_last_promo is empty",
        }
    )
    .fillna("")
)
dictionary.to_csv(out / "07_variable_dictionary.csv", index=False)

baseline_variables = list(dictionary["variable"])
other_columns = [
    "customer_id",
    "account_id",
    "stage",
    "x",
    "y30",
]
followup_columns = ["first_wave_promotion_ts", "first_shipped_ts"]
assert not set(followup_columns) & set(dat.columns), "follow-up times in baseline"
assert set(baseline_variables) == set(dat.columns) - set(other_columns)

days_columns = [v for v in baseline_variables if v.startswith("days_since")]
assert (dat[days_columns].min() > 0).all(), "a baseline event is not before t0"
assert (dat["days_since_last_action"].isna() == (dat["never_action"] == 1)).all()
assert (dat["days_since_last_order"].isna() == (dat["never_order"] == 1)).all()
assert (dat["days_since_last_promo"].isna() == (dat["never_promo"] == 1)).all()

print("\nCandidate baseline variables.")
print(dictionary.to_string(index=False))

groups = dat.groupby(["stage", "x"])
mean = groups[baseline_variables].mean()
median = groups[baseline_variables].median()
var = groups[baseline_variables].var()
missing = dat[baseline_variables].isna().groupby([dat["stage"], dat["x"]]).mean()

log_dat = np.log1p(dat[baseline_variables])
log_groups = log_dat.groupby([dat["stage"], dat["x"]])
log_mean = log_groups.mean()
log_var = log_groups.var()
skewed = [v for v in baseline_variables if v.startswith(("n_", "days_since"))]

stages = ["application, no order", "ordered, not shipped"]
parts = []
for stage in stages:
    treated = (stage, 1)
    control = (stage, 0)
    difference = mean.loc[treated] - mean.loc[control]
    log_difference = log_mean.loc[treated] - log_mean.loc[control]
    pooled_sd = np.sqrt((var.loc[treated] + var.loc[control]) / 2)
    log_sd = np.sqrt((log_var.loc[treated] + log_var.loc[control]) / 2)
    part = pd.DataFrame(
        {
            "mean_promoted": mean.loc[treated],
            "mean_not_promoted": mean.loc[control],
            "median_promoted": median.loc[treated],
            "median_not_promoted": median.loc[control],
            "missing_promoted": missing.loc[treated],
            "missing_not_promoted": missing.loc[control],
            "smd_pooled_sd": difference / pooled_sd.replace(0, np.nan),
            "smd_promoted_sd": difference
            / np.sqrt(var.loc[treated]).replace(0, np.nan),
            "smd_not_promoted_sd": difference
            / np.sqrt(var.loc[control]).replace(0, np.nan),
            "smd_log1p": (log_difference / log_sd.replace(0, np.nan)).where(
                log_sd.index.isin(skewed)
            ),
        }
    )
    part.insert(0, "stage", stage)
    part.insert(1, "variable", part.index)
    parts.append(part)

balance = pd.concat(parts, ignore_index=True)
balance["missing_type"] = np.select(
    [
        (balance["stage"] == "application, no order")
        & (balance["variable"] == "days_since_last_order"),
        balance["missing_promoted"] + balance["missing_not_promoted"] > 0,
    ],
    ["structural: no order in this stage", "event never happened before t0"],
    default="none",
)
balance.to_csv(out / "08_baseline_by_stage_and_promotion.csv", index=False)
print("\nBaseline differences before any adjustment.")
print(
    balance[
        [
            "stage",
            "variable",
            "mean_promoted",
            "mean_not_promoted",
            "smd_pooled_sd",
            "smd_promoted_sd",
            "smd_not_promoted_sd",
            "smd_log1p",
            "missing_type",
        ]
    ].to_string(index=False)
)

variation_parts = []
for stage in stages:
    in_stage = dat[dat["stage"] == stage]
    nonzero = in_stage[baseline_variables].fillna(0) != 0
    part = pd.DataFrame(
        {
            "n_nonzero_promoted": nonzero[in_stage["x"] == 1].sum(),
            "n_nonzero_not_promoted": nonzero[in_stage["x"] == 0].sum(),
            "share_nonzero": nonzero.mean(),
            "n_distinct_values": in_stage[baseline_variables].nunique(),
            "structurally_missing": in_stage[baseline_variables].isna().all(),
        }
    )
    part.insert(0, "stage", stage)
    part.insert(1, "variable", part.index)
    variation_parts.append(part)

variation = pd.concat(variation_parts, ignore_index=True)
variation["constant_in_stage"] = variation["n_distinct_values"] <= 1
variation["rare_in_stage"] = ~variation["constant_in_stage"] & (
    (variation["share_nonzero"] < 0.01)
    | ((variation["share_nonzero"] > 0.99) & (variation["n_distinct_values"] == 2))
)
variation.to_csv(out / "13_variation_by_stage.csv", index=False)
print("\nVariables that are constant or rare within a stage.")
print(
    variation[variation["constant_in_stage"] | variation["rare_in_stage"]].to_string(
        index=False
    )
)

later_promotions = con.execute(
    """
    SELECT c.stage, c.x,
           count(DISTINCT (c.customer_id, c.account_id)) AS n,
           count(DISTINCT (c.customer_id, c.account_id))
               FILTER (p.ts IS NOT NULL) AS n_promoted_later
    FROM cohort_xy c
    LEFT JOIN promos p
      ON c.customer_id = p.customer_id AND c.account_id = p.account_id
     AND p.ts >= $wave_end AND p.ts < $t0 + INTERVAL 30 DAY
    GROUP BY c.stage, c.x
    ORDER BY c.stage, c.x
""",
    {"t0": t0, "wave_end": wave_end},
).df()
later_promotions["share_promoted_later"] = (
    later_promotions["n_promoted_later"] / later_promotions["n"]
)
later_promotions.to_csv(out / "14_later_promotions.csv", index=False)
print("\nPromotions after the wave and within 30 days of t0.")
print(later_promotions.to_string(index=False))

raw_y = groups["y30"].agg(["size", "sum", "mean"]).reset_index()
raw_y.columns = ["stage", "x", "n", "n_shipped_30d", "share_shipped_30d"]
raw_y.to_csv(out / "09_raw_shipments_30d.csv", index=False)
print("\nRaw shipments within 30 days, not adjusted for any variable.")
print(raw_y.to_string(index=False))

by_may14 = dat.groupby(["stage", "promoted_2021_05_14"], as_index=False).agg(
    n=("x", "size"), n_promoted=("x", "sum")
)
by_may14["n_not_promoted"] = by_may14["n"] - by_may14["n_promoted"]
by_may14["share_promoted"] = by_may14["n_promoted"] / by_may14["n"]
by_may14["promoted_per_control"] = by_may14["n_promoted"] / by_may14["n_not_promoted"]
by_may14.to_csv(out / "10_controls_by_may14_promotion.csv", index=False)
print("\nAvailable controls by promotion on 2021-05-14.")
print(by_may14.to_string(index=False))

bins = [0, 7, 30, 60, np.inf]
bin_labels = ["<7 days", "7-30 days", "30-60 days", "60+ days"]
dat["last_action"] = pd.cut(
    dat["days_since_last_action"], bins, right=False, labels=bin_labels
).astype(object)
dat["last_promo"] = pd.cut(
    dat["days_since_last_promo"], bins, right=False, labels=bin_labels
).astype(object)
dat.loc[dat["never_action"] == 1, "last_action"] = "never"
dat.loc[dat["never_promo"] == 1, "last_promo"] = "never"
assert dat[["last_action", "last_promo"]].notna().all().all()
no_recent_action = dat["last_action"].isin(["60+ days", "never"])
assert (no_recent_action == (dat["has_action_60d"] == 0)).all()

cells = dat.groupby(
    ["stage", "promoted_2021_05_14", "last_action", "last_promo"], as_index=False
).agg(n=("x", "size"), n_promoted=("x", "sum"))
cells["n_not_promoted"] = cells["n"] - cells["n_promoted"]
cells["share_promoted"] = cells["n_promoted"] / cells["n"]
cells["few_controls_coarse"] = (cells["n_promoted"] > 0) & (
    (cells["share_promoted"] > 0.95) | (cells["n_not_promoted"] < 20)
)
assert cells["n"].sum() == len(dat)
cells.to_csv(out / "11_coarse_combinations.csv", index=False)
print("\nCoarse combinations; not a propensity score overlap check.")
print(cells.to_string(index=False))

per_customer = dat.groupby("customer_id", as_index=False).agg(
    n_accounts_before_t0=("n_accounts_before_t0", "first"),
    n_journeys_in_cohort=("x", "size"),
    n_promoted=("x", "sum"),
)
per_customer["mixed_promotion"] = (per_customer["n_promoted"] > 0) & (
    per_customer["n_promoted"] < per_customer["n_journeys_in_cohort"]
)
accounts = pd.DataFrame(
    {
        "customers_in_cohort": [len(per_customer)],
        "with_2_or_more_accounts_before_t0": [
            (per_customer["n_accounts_before_t0"] >= 2).sum()
        ],
        "with_2_or_more_journeys_in_cohort": [
            (per_customer["n_journeys_in_cohort"] >= 2).sum()
        ],
        "with_promoted_and_not_promoted_journeys": [
            per_customer["mixed_promotion"].sum()
        ],
    }
).T.reset_index()
accounts.columns = ["group", "n_customers"]
accounts.to_csv(out / "12_several_accounts.csv", index=False)
print("\nCustomers with several accounts.")
print(accounts.to_string(index=False))
