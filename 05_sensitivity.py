import argparse
from itertools import product
from pathlib import Path

import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import norm

folder = Path(__file__).resolve().parent

parser = argparse.ArgumentParser()
parser.add_argument("--cohort", default=folder / "cohort_output")
parser.add_argument("--propensity", default=folder / "propensity_output")
parser.add_argument("--ett", default=folder / "ett_output")
parser.add_argument("--output", default=folder / "sensitivity_output")
args = parser.parse_args()

cohort_path = Path(args.cohort).expanduser() / "cohort_baseline.parquet"
scores_path = Path(args.propensity).expanduser() / "propensity_scores.parquet"
ett_path = Path(args.ett).expanduser() / "01_ett_estimates.csv"
out = Path(args.output).expanduser()

assert cohort_path.exists(), f"Input file not found: {cohort_path.resolve()}"
assert scores_path.exists(), f"Input file not found: {scores_path.resolve()}"
assert ett_path.exists(), f"Input file not found: {ett_path.resolve()}"
out.mkdir(parents=True, exist_ok=True)

X = "x"
Y = "y30"
Z_common = [
    "promoted_2021_05_14",
    "n_promos_30d",
    "days_since_first_event",
    "days_since_last_event",
    "n_actions_7d",
    "n_actions_days_8_to_30",
    "days_since_first_application",
    "web_approved",
    "phone_approved",
    "web_declined",
    "n_accounts_before_t0",
]
Z_ordered = [
    "days_since_last_order",
    "web_order",
    "phone_order",
    "downpayment_placed",
    "downpayment_cleared",
    "account_activated",
]
no_order = "application, no order"
ordered = "ordered, not shipped"
Z_revised = {
    no_order: [*Z_common, "account_activated"],
    ordered: [*Z_common, *Z_ordered],
}
Z_binary = {
    no_order: [
        "promoted_2021_05_14",
        "web_approved",
        "phone_approved",
        "web_declined",
        "account_activated",
    ],
    ordered: [
        "promoted_2021_05_14",
        "web_approved",
        "phone_approved",
        "web_declined",
        "web_order",
        "phone_order",
        "downpayment_placed",
        "downpayment_cleared",
        "account_activated",
    ],
}
xgb_params = {
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "n_estimators": 200,
    "learning_rate": 0.05,
    "max_depth": 3,
    "min_child_weight": 20,
    "reg_lambda": 5.0,
    "tree_method": "hist",
    "n_jobs": 4,
    "random_state": 2026,
}
ps_clip = 1e-6
critical_value = norm.ppf(0.975)
true_risk_ratios = [0.80, 0.90, 1.00, 1.10, 1.25]
confounder_strengths = [1.00, 1.10, 1.25, 1.50, 2.00]
sparse_share = 0.01
sparse_count = 50

cohort_sql = str(cohort_path).replace("'", "''")
scores_sql = str(scores_path).replace("'", "''")
cohort = duckdb.connect().execute(f"FROM read_parquet('{cohort_sql}')").df()
scores = duckdb.connect().execute(f"FROM read_parquet('{scores_sql}')").df()
keys = ["customer_id", "account_id", "stage", X]
dat = cohort.merge(scores[[*keys, "fold"]], on=keys, how="inner", validate="one_to_one")
dat = dat.sort_values(["customer_id", "account_id"], ignore_index=True)
dat["n_actions_days_8_to_30"] = dat["n_actions_30d"] - dat["n_actions_7d"]
dat[Y] = dat[Y].astype(int)

assert len(dat) == len(cohort) == len(scores)
assert set(dat["stage"]) == {no_order, ordered}
assert set(dat[X]) == {0, 1} and set(dat[Y]) == {0, 1}
assert set(dat["fold"]) == set(range(5))
assert dat[Z_common].notna().all(axis=None)
assert dat.loc[dat["stage"] == ordered, Z_ordered].notna().all(axis=None)
assert dat[Z_binary[ordered]].isin([0, 1]).all(axis=None)

tasks = [(no_order, hidden) for hidden in ["none", *Z_revised[no_order]]]
tasks = tasks + [(ordered, hidden) for hidden in ["none", *Z_revised[ordered]]]
hidden_names = ["none", *Z_revised[ordered]]
dat[[f"pi_{hidden}" for hidden in hidden_names]] = np.nan
dat[[f"mu0_{hidden}" for hidden in hidden_names]] = np.nan
for (stage, hidden), fold in product(tasks, range(5)):
    Z = [v for v in Z_revised[stage] if v != hidden]
    train = dat[(dat["stage"] == stage) & (dat["fold"] != fold)]
    test = dat[(dat["stage"] == stage) & (dat["fold"] == fold)]
    train_control = train[train[X] == 0]

    model_pi = xgb.XGBClassifier(**xgb_params)
    model_pi.fit(train[Z], train[X])
    dat.loc[test.index, f"pi_{hidden}"] = model_pi.predict_proba(test[Z])[:, 1]

    model_mu0 = xgb.XGBClassifier(**xgb_params)
    model_mu0.fit(train_control[Z], train_control[Y])
    dat.loc[test.index, f"mu0_{hidden}"] = model_mu0.predict_proba(test[Z])[:, 1]

drop_rows = []
for stage, hidden in tasks:
    d = dat[dat["stage"] == stage]
    x = d[X].to_numpy()
    y = d[Y].to_numpy()
    pi = d[f"pi_{hidden}"].clip(ps_clip, 1 - ps_clip).to_numpy()
    mu0 = d[f"mu0_{hidden}"].to_numpy()
    assert np.isfinite(pi).all() and np.isfinite(mu0).all()
    share = x.mean()
    risk_x1 = y[x == 1].mean()
    risk0_scores = (x * mu0 + (1 - x) * pi / (1 - pi) * (y - mu0)) / share
    risk_x0 = risk0_scores.mean()
    influence_x1 = x * (y - risk_x1) / share
    influence_x0 = risk0_scores - x * risk_x0 / share
    influence = pd.DataFrame(
        {
            "ett": influence_x1 - influence_x0,
            "log_rr": influence_x1 / risk_x1 - influence_x0 / risk_x0,
        },
        index=d.index,
    )
    by_customer = influence.groupby(d["customer_id"]).sum() / len(d)
    n_customers = len(by_customer)
    se = np.sqrt((by_customer**2).sum() * n_customers / (n_customers - 1))
    rr = risk_x1 / risk_x0
    drop_rows.append(
        {
            "stage": stage,
            "hidden": hidden,
            "risk_x1": risk_x1,
            "risk_x0": risk_x0,
            "ett": risk_x1 - risk_x0,
            "ett_low": risk_x1 - risk_x0 - critical_value * se["ett"],
            "ett_high": risk_x1 - risk_x0 + critical_value * se["ett"],
            "risk_ratio": rr,
            "rr_low": rr * np.exp(-critical_value * se["log_rr"]),
            "rr_high": rr * np.exp(critical_value * se["log_rr"]),
        }
    )

drop_one = pd.DataFrame(drop_rows)
reference = drop_one[drop_one["hidden"] == "none"].set_index("stage")
drop_one["shift_in_ett"] = drop_one["ett"] - drop_one["stage"].map(reference["ett"])
drop_one.to_csv(out / "01_hide_one_covariate.csv", index=False)
print("\nETT after hiding one covariate at a time.")
print(drop_one.to_string(index=False))

estimates = pd.read_csv(ett_path).set_index(["specification", "estimand"])["estimate"]
hidden_activation = drop_one[drop_one["hidden"] == "account_activated"]
original = hidden_activation.set_index("stage")["ett"]
for stage in [no_order, ordered]:
    expected = estimates[("revised Z: xgboost", stage)]
    assert np.isclose(reference.loc[stage, "ett"], expected, atol=1e-9)
expected = estimates[("original Z: xgboost", no_order)]
assert np.isclose(original[no_order], expected, atol=1e-9)

e_value_inputs = [
    ("revised Z", no_order, "none"),
    ("original Z", no_order, "account_activated"),
    ("revised Z", ordered, "none"),
]
e_value_rows = []
for (specification, stage, hidden), true_rr in product(
    e_value_inputs, true_risk_ratios
):
    r = drop_one[(drop_one["stage"] == stage) & (drop_one["hidden"] == hidden)]
    r = r.iloc[0]
    ratio = max(r["risk_ratio"] / true_rr, true_rr / r["risk_ratio"])
    limit_ratio = max(r["rr_low"] / true_rr, true_rr / r["rr_high"], 1)
    e_value_rows.append(
        {
            "specification": specification,
            "stage": stage,
            "risk_ratio": r["risk_ratio"],
            "rr_low": r["rr_low"],
            "rr_high": r["rr_high"],
            "true_risk_ratio": true_rr,
            "e_value_estimate": ratio + np.sqrt(max(0, ratio * (ratio - 1))),
            "e_value_interval": limit_ratio
            + np.sqrt(max(0, limit_ratio * (limit_ratio - 1))),
        }
    )

e_values = pd.DataFrame(e_value_rows)
e_values.to_csv(out / "02_e_values.csv", index=False)
print("\nConfounding needed to move the estimate to each true risk ratio.")
print(e_values.to_string(index=False))

benchmarks = [(no_order, hidden) for hidden in Z_binary[no_order]]
benchmarks = benchmarks + [(ordered, hidden) for hidden in Z_binary[ordered]]
dat[[f"q1_{hidden}" for hidden in Z_binary[ordered]]] = np.nan
dat[[f"q0_{hidden}" for hidden in Z_binary[ordered]]] = np.nan
dat[[f"risk_z1_{hidden}" for hidden in Z_binary[ordered]]] = np.nan
dat[[f"risk_z0_{hidden}" for hidden in Z_binary[ordered]]] = np.nan
for (stage, hidden), fold in product(benchmarks, range(5)):
    Z = Z_revised[stage]
    selection_vars = [X, *[v for v in Z if v != hidden]]
    train = dat[(dat["stage"] == stage) & (dat["fold"] != fold)]
    test = dat[(dat["stage"] == stage) & (dat["fold"] == fold)]
    train_control = train[train[X] == 0]
    if train[hidden].nunique() < 2 or train_control[hidden].nunique() < 2:
        continue

    selection_model = xgb.XGBClassifier(**xgb_params)
    selection_model.fit(train[selection_vars], train[hidden])
    d1 = test[selection_vars].assign(**{X: 1})
    d0 = test[selection_vars].assign(**{X: 0})
    dat.loc[test.index, f"q1_{hidden}"] = selection_model.predict_proba(d1)[:, 1]
    dat.loc[test.index, f"q0_{hidden}"] = selection_model.predict_proba(d0)[:, 1]

    outcome_model = xgb.XGBClassifier(**xgb_params)
    outcome_model.fit(train_control[Z], train_control[Y])
    d1 = test[Z].assign(**{hidden: 1})
    d0 = test[Z].assign(**{hidden: 0})
    dat.loc[test.index, f"risk_z1_{hidden}"] = outcome_model.predict_proba(d1)[:, 1]
    dat.loc[test.index, f"risk_z0_{hidden}"] = outcome_model.predict_proba(d0)[:, 1]

benchmark_rows = []
for stage, hidden in benchmarks:
    promoted = dat[(dat["stage"] == stage) & (dat[X] == 1)]
    control = dat[(dat["stage"] == stage) & (dat[X] == 0)]
    p1 = promoted[f"q1_{hidden}"].mean(skipna=False)
    p0 = promoted[f"q0_{hidden}"].mean(skipna=False)
    risk_z1 = promoted[f"risk_z1_{hidden}"].mean(skipna=False)
    risk_z0 = promoted[f"risk_z0_{hidden}"].mean(skipna=False)
    counts = [
        (promoted[hidden] == 1).sum(),
        (promoted[hidden] == 0).sum(),
        (control[hidden] == 1).sum(),
        (control[hidden] == 0).sum(),
    ]
    smallest_share = np.min([p1, 1 - p1, p0, 1 - p0])
    row = {
        "stage": stage,
        "hidden": hidden,
        "status": "estimated",
        "n_promoted_z1": counts[0],
        "n_promoted_z0": counts[1],
        "n_not_promoted_z1": counts[2],
        "n_not_promoted_z0": counts[3],
        "share_z1_promoted": p1,
        "share_z1_not_promoted": p0,
        "risk_z1": risk_z1,
        "risk_z0": risk_z0,
        "rr_zy": np.nan,
        "rr_xz_overstating": np.nan,
        "rr_xz_understating": np.nan,
        "risk_ratio": reference.loc[stage, "risk_ratio"],
        "rr_lower_bound": np.nan,
        "rr_upper_bound": np.nan,
        "ett_lower_bound": np.nan,
        "ett_upper_bound": np.nan,
    }
    if not (smallest_share > 0 and risk_z1 > 0 and risk_z0 > 0):
        row["status"] = "not estimable"
        benchmark_rows.append(row)
        continue

    if smallest_share < sparse_share or min(counts) < sparse_count:
        row["status"] = "sparse"

    r = reference.loc[stage]
    rr_zy = max(risk_z1 / risk_z0, risk_z0 / risk_z1)
    rr_xz_up = max(p1 / p0, (1 - p1) / (1 - p0))
    rr_xz_down = max(p0 / p1, (1 - p0) / (1 - p1))
    bias_up = rr_xz_up * rr_zy / (rr_xz_up + rr_zy - 1)
    bias_down = rr_xz_down * rr_zy / (rr_xz_down + rr_zy - 1)
    row["rr_zy"] = rr_zy
    row["rr_xz_overstating"] = rr_xz_up
    row["rr_xz_understating"] = rr_xz_down
    row["rr_lower_bound"] = r["risk_ratio"] / bias_up
    row["rr_upper_bound"] = r["risk_ratio"] * bias_down
    row["ett_lower_bound"] = r["risk_x1"] - r["risk_x0"] * bias_up
    row["ett_upper_bound"] = r["risk_x1"] - r["risk_x0"] / bias_down
    benchmark_rows.append(row)

benchmark = pd.DataFrame(benchmark_rows)
benchmark.to_csv(out / "03_covariate_benchmarks.csv", index=False)
print("\nA hidden confounder as strong as each binary covariate.")
print(benchmark.to_string(index=False))

range_rows = []
for strength in confounder_strengths:
    bias = strength**2 / (2 * strength - 1)
    low = reference["risk_x1"] - reference["risk_x0"] * bias
    high = reference["risk_x1"] - reference["risk_x0"] / bias
    range_rows.append(
        {
            "rr_xu_and_rr_uy": strength,
            "bias_factor": bias,
            "no_order_ett_low": low[no_order],
            "no_order_ett_high": high[no_order],
            "ordered_ett_low": low[ordered],
            "ordered_ett_high": high[ordered],
            "difference_low": low[ordered] - high[no_order],
            "difference_high": high[ordered] - low[no_order],
        }
    )

ranges = pd.DataFrame(range_rows)
ranges.to_csv(out / "04_ranges_by_strength.csv", index=False)
print("\nPoint-estimate ranges for a confounder of a given strength in each stage.")
print(ranges.to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(13, 6))
for ax, stage in zip(axes, [no_order, ordered]):
    r = drop_one[drop_one["stage"] == stage]
    positions = np.arange(len(r))[::-1]
    xerr = 100 * np.vstack([r["ett"] - r["ett_low"], r["ett_high"] - r["ett"]])
    ax.errorbar(
        100 * r["ett"],
        positions,
        xerr=xerr,
        fmt="o",
        color="#215f9e",
        capsize=3,
    )
    ax.axvline(0, color="#c0392b", linestyle="--", linewidth=1)
    ax.axvline(100 * reference.loc[stage, "ett"], color="#215f9e", linewidth=0.8)
    ax.set_yticks(positions, r["hidden"])
    ax.set(
        title=stage,
        xlabel="ETT in percentage points (95% CI)",
        ylabel="Hidden covariate",
    )
fig.tight_layout()
fig.savefig(out / "05_hide_one_covariate.png", dpi=150)
plt.close(fig)
