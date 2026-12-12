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
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

folder = Path(__file__).resolve().parent

parser = argparse.ArgumentParser()
parser.add_argument("--cohort", default=folder / "cohort_output")
parser.add_argument("--propensity", default=folder / "propensity_output")
parser.add_argument("--output", default=folder / "ett_output")
args = parser.parse_args()

cohort_path = Path(args.cohort).expanduser() / "cohort_baseline.parquet"
scores_path = Path(args.propensity).expanduser() / "propensity_scores.parquet"
dictionary_path = Path(args.cohort).expanduser() / "07_variable_dictionary.csv"
out = Path(args.output).expanduser()

assert cohort_path.exists(), f"Input file not found: {cohort_path.resolve()}"
assert scores_path.exists(), f"Input file not found: {scores_path.resolve()}"
assert dictionary_path.exists(), f"Input file not found: {dictionary_path.resolve()}"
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
difference = "difference in stage ETTs (ordered - no order)"
Z_sets = {
    (no_order, "original"): Z_common,
    (no_order, "revised"): [*Z_common, "account_activated"],
    (ordered, "original"): [*Z_common, *Z_ordered],
}
specifications = {
    "original Z: xgboost": ("ps_xgboost", "original", 1.0),
    "original Z: xgboost, PS <= 0.975": ("ps_xgboost", "original", 0.975),
    "original Z: xgboost, PS <= 0.950": ("ps_xgboost", "original", 0.950),
    "original Z: xgboost, PS <= 0.900": ("ps_xgboost", "original", 0.900),
    "original Z: logistic": ("ps_logistic", "original", 1.0),
    "revised Z: xgboost": ("ps_xgboost_revised", "revised", 1.0),
    "revised Z: xgboost, PS <= 0.975": ("ps_xgboost_revised", "revised", 0.975),
    "revised Z: xgboost, PS <= 0.950": ("ps_xgboost_revised", "revised", 0.950),
    "revised Z: xgboost, PS <= 0.900": ("ps_xgboost_revised", "revised", 0.900),
    "revised Z: logistic": ("ps_logistic_revised", "revised", 1.0),
}
adjustment_sets = {
    (no_order, "original"): "original 11 variables",
    (no_order, "revised"): "original 11 variables + account_activated",
    (ordered, "original"): "original 17 variables",
    (ordered, "revised"): "original 17 variables, unchanged",
    (difference, "original"): "original in both stages",
    (difference, "revised"): "revised in the no-order stage only",
}
ci_methods = {
    False: "customer-clustered Wald",
    True: "approximate: treats retained sample as fixed",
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

cohort_sql = str(cohort_path).replace("'", "''")
scores_sql = str(scores_path).replace("'", "''")
cohort = duckdb.connect().execute(f"FROM read_parquet('{cohort_sql}')").df()
scores = duckdb.connect().execute(f"FROM read_parquet('{scores_sql}')").df()
ps_names = ["ps_xgboost", "ps_logistic"]
keys = ["customer_id", "account_id", "stage", X]
dat = cohort.merge(
    scores[[*keys, "fold", *ps_names]],
    on=keys,
    how="inner",
    validate="one_to_one",
)
dat = dat.sort_values(["customer_id", "account_id"], ignore_index=True)
dat["n_actions_days_8_to_30"] = dat["n_actions_30d"] - dat["n_actions_7d"]
baseline_variables = list(pd.read_csv(dictionary_path)["variable"])
baseline_variables.append("n_actions_days_8_to_30")

assert len(dat) == len(cohort) == len(scores)
assert set(dat["stage"]) == {no_order, ordered}
assert set(dat[X]) == {0, 1} and set(dat[Y]) == {0, 1}
assert dat[ps_names].ge(0).all(axis=None)
assert dat[ps_names].le(1).all(axis=None)
assert set(dat["fold"]) == set(range(5))
assert (dat.groupby("stage")["fold"].nunique() == 5).all()
assert (dat.groupby(["stage", "customer_id"])["fold"].nunique() == 1).all()
assert (dat["n_actions_days_8_to_30"] >= 0).all()
dat[Y] = dat[Y].astype(int)

fitted = ["mu0_original", "mu0_revised", "ps_xgboost_revised", "ps_logistic_revised"]
dat[fitted] = np.nan
for ((stage, z_set), Z), fold in product(Z_sets.items(), range(5)):
    train = dat[(dat["stage"] == stage) & (dat["fold"] != fold)]
    test = dat[(dat["stage"] == stage) & (dat["fold"] == fold)]
    train_control = train[train[X] == 0]
    assert train[Z].notna().all(axis=None) and test[Z].notna().all(axis=None)
    assert train[X].nunique() == 2, f"one treatment group in training: {stage}"
    assert train_control[Y].nunique() == 2, f"one outcome in training: {stage}"

    model_mu0 = xgb.XGBClassifier(**xgb_params)
    model_mu0.fit(train_control[Z], train_control[Y])
    dat.loc[test.index, f"mu0_{z_set}"] = model_mu0.predict_proba(test[Z])[:, 1]

    if z_set == "revised":
        model_pi = xgb.XGBClassifier(**xgb_params)
        model_pi.fit(train[Z], train[X])
        pi = model_pi.predict_proba(test[Z])[:, 1]
        dat.loc[test.index, "ps_xgboost_revised"] = pi

        model_pi = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        model_pi.fit(train[Z], train[X])
        pi = model_pi.predict_proba(test[Z])[:, 1]
        dat.loc[test.index, "ps_logistic_revised"] = pi

is_ordered = dat["stage"] == ordered
dat.loc[is_ordered, "mu0_revised"] = dat.loc[is_ordered, "mu0_original"]
dat.loc[is_ordered, "ps_xgboost_revised"] = dat.loc[is_ordered, "ps_xgboost"]
dat.loc[is_ordered, "ps_logistic_revised"] = dat.loc[is_ordered, "ps_logistic"]
assert dat[fitted].notna().all(axis=None)

result_rows = []
influence_parts = [
    pd.DataFrame(
        {
            "specification": pd.Series(dtype="str"),
            "stage": pd.Series(dtype="str"),
            "customer_id": pd.Series(dtype="int64"),
            "influence": pd.Series(dtype="float64"),
        }
    )
]
balance_parts = [
    pd.DataFrame(
        {
            "specification": pd.Series(dtype="str"),
            "stage": pd.Series(dtype="str"),
            "variable": pd.Series(dtype="str"),
            "in_z": pd.Series(dtype="bool"),
            "smd_before": pd.Series(dtype="float64"),
            "smd_after": pd.Series(dtype="float64"),
        }
    )
]
empty_results = {
    "n_clipped": np.nan,
    "effective_controls": np.nan,
    "weight_share_top_1_percent": np.nan,
    "max_abs_smd_z": np.nan,
    "worst_variable_z": None,
    "activated_smd_before": np.nan,
    "activated_smd_after": np.nan,
    "shipped_promoted": np.nan,
    "shipped_if_not_promoted": np.nan,
    "counterfactual_in_0_1": None,
    "raw_difference": np.nan,
    "estimate": np.nan,
    "se": np.nan,
}
for (label, (ps_name, z_set, bound)), stage in product(
    specifications.items(), [no_order, ordered]
):
    Z = Z_sets.get((stage, z_set), Z_sets[(stage, "original")])
    full = dat[dat["stage"] == stage]
    d = full[full[ps_name] <= bound]
    x = d[X].to_numpy()
    y = d[Y].to_numpy()
    n_customers = d["customer_id"].nunique()
    row = {
        "specification": label,
        "estimand": stage,
        "adjustment_set": adjustment_sets[(stage, z_set)],
        "status": "estimated",
        "ci_method": ci_methods[bound < 1],
        "n_promoted": (x == 1).sum(),
        "share_promoted_kept": (x == 1).sum() / full[X].sum(),
        "n_not_promoted": (x == 0).sum(),
        "n_customers": n_customers,
        **empty_results,
    }
    pi = d[ps_name].clip(ps_clip, 1 - ps_clip).to_numpy()
    w = pi / (1 - pi)
    w_control = np.sort(w[x == 0])[::-1]
    if (
        min((x == 1).sum(), (x == 0).sum(), (w_control**2).sum()) <= 0
        or n_customers < 2
    ):
        row["status"] = "not estimable"
        result_rows.append(row)
        continue

    mu0 = d[f"mu0_{z_set}"].to_numpy()
    aipw_scores = (x * (y - mu0) - (1 - x) * w * (y - mu0)) / x.mean()
    ETT = aipw_scores.mean()
    influence = pd.Series((aipw_scores - x * ETT / x.mean()) / len(d), index=d.index)
    by_customer = influence.groupby(d["customer_id"]).sum()
    variance = (by_customer**2).sum() * n_customers / (n_customers - 1)
    influence_parts.append(
        pd.DataFrame(
            {
                "specification": label,
                "stage": stage,
                "customer_id": d["customer_id"],
                "influence": influence,
            }
        )
    )

    promoted = d.loc[x == 1, baseline_variables]
    control = d.loc[x == 0, baseline_variables]
    w_rows = pd.Series(w[x == 0], index=control.index)
    weighted_sum = control.mul(w_rows, axis=0).sum()
    weight_sum = control.notna().mul(w_rows, axis=0).sum().replace(0, np.nan)
    var_promoted = full.loc[full[X] == 1, baseline_variables].var()
    var_control = full.loc[full[X] == 0, baseline_variables].var()
    sd = np.sqrt((var_promoted + var_control) / 2).replace(0, np.nan)
    balance = pd.DataFrame(
        {
            "specification": label,
            "stage": stage,
            "variable": baseline_variables,
            "in_z": [v in Z for v in baseline_variables],
            "smd_before": ((promoted.mean() - control.mean()) / sd).to_numpy(),
            "smd_after": (
                (promoted.mean() - weighted_sum / weight_sum) / sd
            ).to_numpy(),
        }
    ).set_index("variable", drop=False)
    balance_parts.append(balance)
    smd_z = balance.loc[Z, "smd_after"].abs().dropna()
    if len(smd_z) > 0:
        row["max_abs_smd_z"] = smd_z.max()
        row["worst_variable_z"] = smd_z.idxmax()

    shipped_if_not_promoted = y[x == 1].mean() - ETT
    n_top = max(1, round(0.01 * len(w_control)))
    row.update(
        {
            "n_clipped": (~d[ps_name].between(ps_clip, 1 - ps_clip)).sum(),
            "effective_controls": w_control.sum() ** 2 / (w_control**2).sum(),
            "weight_share_top_1_percent": w_control[:n_top].sum() / w_control.sum(),
            "activated_smd_before": balance.loc["account_activated", "smd_before"],
            "activated_smd_after": balance.loc["account_activated", "smd_after"],
            "shipped_promoted": y[x == 1].mean(),
            "shipped_if_not_promoted": shipped_if_not_promoted,
            "counterfactual_in_0_1": 0 <= shipped_if_not_promoted <= 1,
            "raw_difference": y[x == 1].mean() - y[x == 0].mean(),
            "estimate": ETT,
            "se": np.sqrt(variance),
        }
    )
    result_rows.append(row)

influences = pd.concat(influence_parts, ignore_index=True)
stage_results = pd.DataFrame(result_rows).set_index(["specification", "estimand"])
for label, (ps_name, z_set, bound) in specifications.items():
    by_stage = stage_results.loc[label]
    part = influences[influences["specification"] == label]
    signed = part["influence"].where(part["stage"] == ordered, -part["influence"])
    by_customer = signed.groupby(part["customer_id"]).sum()
    n_customers = len(by_customer)
    row = {
        "specification": label,
        "estimand": difference,
        "adjustment_set": adjustment_sets[(difference, z_set)],
        "status": "estimated",
        "ci_method": ci_methods[bound < 1],
        "n_customers": n_customers,
        "estimate": np.nan,
        "se": np.nan,
    }
    if (by_stage["status"] != "estimated").any() or n_customers < 2:
        row["status"] = "not estimable"
        result_rows.append(row)
        continue

    variance = (by_customer**2).sum() * n_customers / (n_customers - 1)
    row["estimate"] = (
        by_stage.loc[ordered, "estimate"] - by_stage.loc[no_order, "estimate"]
    )
    row["se"] = np.sqrt(variance)
    result_rows.append(row)

results = pd.DataFrame(result_rows)
results["ci_low"] = results["estimate"] - critical_value * results["se"]
results["ci_high"] = results["estimate"] + critical_value * results["se"]
results.to_csv(out / "01_ett_estimates.csv", index=False)
print("\nAIPW estimates of the effect on the promoted, shipment within 30 days.")
shown = ["specification", "estimand", "status", "estimate", "se", "ci_low", "ci_high"]
print(results[shown].to_string(index=False))

print("\nOverlap and balance behind each estimate.")
shown = [
    "specification",
    "estimand",
    "share_promoted_kept",
    "n_clipped",
    "effective_controls",
    "weight_share_top_1_percent",
    "max_abs_smd_z",
    "worst_variable_z",
    "activated_smd_before",
    "activated_smd_after",
    "counterfactual_in_0_1",
]
print(results.loc[results["estimand"] != difference, shown].to_string(index=False))

balances = pd.concat(balance_parts, ignore_index=True)
balances.to_csv(out / "02_balance_by_specification.csv", index=False)

layer_rows = []
for (label, (ps_name, z_set, bound)), stage, on_may14 in product(
    specifications.items(), [no_order, ordered], [0, 1]
):
    full = dat[(dat["stage"] == stage) & (dat["promoted_2021_05_14"] == on_may14)]
    d = full[full[ps_name] <= bound]
    n_promoted = (d[X] == 1).sum()
    n_control = (d[X] == 0).sum()
    row = {
        "specification": label,
        "stage": stage,
        "promoted_2021_05_14": on_may14,
        "n_promoted": n_promoted,
        "share_promoted_kept": n_promoted / (full[X] == 1).sum(),
        "n_not_promoted": n_control,
        "share_not_promoted_kept": n_control / (full[X] == 0).sum(),
        "effective_controls": np.nan,
        "max_weight": np.nan,
        "weight_share_top_1_percent": np.nan,
    }
    if n_control > 0:
        pi = d.loc[d[X] == 0, ps_name].clip(ps_clip, 1 - ps_clip)
        w = (pi / (1 - pi)).sort_values(ascending=False)
        n_top = max(1, round(0.01 * n_control))
        row["effective_controls"] = w.sum() ** 2 / (w**2).sum()
        row["max_weight"] = w.max()
        row["weight_share_top_1_percent"] = w.iloc[:n_top].sum() / w.sum()
    layer_rows.append(row)

layers = pd.DataFrame(layer_rows)
layers.to_csv(out / "05_overlap_by_may14.csv", index=False)
print("\nOverlap by whether the journey was promoted on 2021-05-14.")
print(layers.to_string(index=False))

calibration_rows = []
for stage, z_set in Z_sets:
    control = dat[(dat["stage"] == stage) & (dat[X] == 0)]
    calibration_rows.append(
        {
            "stage": stage,
            "z_set": z_set,
            "n_not_promoted": len(control),
            "n_shipped": control[Y].sum(),
            "observed_share": control[Y].mean(),
            "mean_prediction": control[f"mu0_{z_set}"].mean(),
            "brier_score": ((control[Y] - control[f"mu0_{z_set}"]) ** 2).mean(),
            "brier_score_constant": control[Y].var(ddof=0),
        }
    )

calibration = pd.DataFrame(calibration_rows)
calibration.to_csv(out / "03_outcome_model.csv", index=False)
print("\nCross-fitted outcome model among the not promoted.")
print(calibration.to_string(index=False))

labels = list(specifications)
positions = pd.Series(range(len(labels))[::-1], index=labels)
fig, axes = plt.subplots(1, 3, figsize=(14, 6), sharey=True)
for ax, (estimand, (trimmed, method)) in zip(
    np.repeat(axes, 2), product([no_order, ordered, difference], ci_methods.items())
):
    r = results[(results["estimand"] == estimand) & (results["ci_method"] == method)]
    r = r[r["status"] == "estimated"]
    ax.axvline(0, color="#c0392b", linestyle="--", linewidth=1)
    ax.set(title=estimand, xlabel="Percentage points (95% CI)")
    if len(r) == 0:
        continue

    ax.errorbar(
        100 * r["estimate"],
        positions[r["specification"]],
        xerr=100 * critical_value * r["se"],
        fmt="o",
        color="#215f9e",
        markerfacecolor="white" if trimmed else "#215f9e",
        capsize=3,
    )
axes[0].set_yticks(positions, labels)
fig.text(
    0.01,
    0.01,
    "Hollow points: trimmed samples with a different promoted population. "
    "Their intervals treat the retained sample as fixed.\n"
    "Revised Z adds account_activated in the no-order stage only; "
    "the ordered stage is unchanged.",
    fontsize=9,
)
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(out / "04_ett_estimates.png", dpi=150)
plt.close(fig)
