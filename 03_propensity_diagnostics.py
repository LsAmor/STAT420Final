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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import (
    LeaveOneGroupOut,
    StratifiedGroupKFold,
    cross_val_predict,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

folder = Path(__file__).resolve().parent

parser = argparse.ArgumentParser()
parser.add_argument("--input", default=folder / "cohort_output")
args = parser.parse_args()

cohort_path = Path(args.input).expanduser() / "cohort_baseline.parquet"
dictionary_path = Path(args.input).expanduser() / "07_variable_dictionary.csv"
out = folder / "propensity_output"

assert cohort_path.exists(), f"Input file not found: {cohort_path.resolve()}"
assert dictionary_path.exists(), f"Input file not found: {dictionary_path.resolve()}"
out.mkdir(exist_ok=True)

X = "x"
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
Z = {
    "application, no order": Z_common,
    "ordered, not shipped": [*Z_common, *Z_ordered],
}

cohort_sql = str(cohort_path).replace("'", "''")
dat = duckdb.connect().execute(f"""
    SELECT * EXCLUDE (y30)
    FROM read_parquet('{cohort_sql}')
    ORDER BY customer_id, account_id
""").df()
dat["n_actions_days_8_to_30"] = dat["n_actions_30d"] - dat["n_actions_7d"]
assert (dat["n_actions_days_8_to_30"] >= 0).all()

baseline_variables = list(pd.read_csv(dictionary_path)["variable"])
baseline_variables.append("n_actions_days_8_to_30")
assert set(Z_common + Z_ordered) <= set(baseline_variables)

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

models = {
    "xgboost": xgb.XGBClassifier(**xgb_params),
    "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
}
ps_clip = 1e-6
upper_bounds = [1.0, 0.975, 0.95, 0.90]
layers = {"all": [0, 1], "not on 05-14": [0], "on 05-14": [1]}

dat["fold"] = -1
for stage, z in Z.items():
    d = dat[dat["stage"] == stage]
    assert d[z].notna().all().all(), f"missing values in Z for {stage}"

    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=2026)
    splits = folds.split(d[z], d[X], groups=d["customer_id"])
    for fold, (train, test) in enumerate(splits):
        dat.loc[d.index[test], "fold"] = fold

assert (dat["fold"] >= 0).all()
assert (dat.groupby(["stage", "customer_id"])["fold"].nunique() == 1).all()
fold_shares = dat.groupby(["stage", "fold"])[X].mean()
assert fold_shares.between(0, 1, inclusive="neither").all()

model_rows = []
for name in models:
    dat[f"ps_{name}"] = np.nan

for stage, name in product(Z, models):
    d = dat[dat["stage"] == stage]
    ps = cross_val_predict(
        models[name],
        d[Z[stage]],
        d[X],
        groups=d["fold"],
        cv=LeaveOneGroupOut(),
        method="predict_proba",
    )[:, 1]
    dat.loc[d.index, f"ps_{name}"] = ps
    model_rows.append(
        {
            "stage": stage,
            "model": name,
            "n_variables": len(Z[stage]),
            "min_fold_share_promoted": fold_shares[stage].min(),
            "max_fold_share_promoted": fold_shares[stage].max(),
            "auc": roc_auc_score(d[X], ps),
            "log_loss": log_loss(d[X], ps),
            "mean_ps": ps.mean(),
            "share_promoted": d[X].mean(),
            "max_ps": ps.max(),
            "n_clipped": ((ps < ps_clip) | (ps > 1 - ps_clip)).sum(),
        }
    )

for name in models:
    ps = dat[f"ps_{name}"]
    assert ps.between(0, 1).all()
    clipped = ps.clip(ps_clip, 1 - ps_clip)
    dat[f"w_{name}"] = np.where(dat[X] == 1, 1, clipped / (1 - clipped))

model_table = pd.DataFrame(model_rows)
model_table.to_csv(out / "01_propensity_models.csv", index=False)
print("\nCross-fitted propensity models.")
print(model_table.to_string(index=False))

overlap_rows = []
balance_parts = []
for stage, name, bound, layer in product(Z, models, upper_bounds, layers):
    full = dat[(dat["stage"] == stage) & dat["promoted_2021_05_14"].isin(layers[layer])]
    kept = full[full[f"ps_{name}"] <= bound]
    full_treated = full[full[X] == 1]
    full_control = full[full[X] == 0]
    treated = kept[kept[X] == 1]
    control = kept[kept[X] == 0]
    assert len(treated) > 0 and len(control) > 0, f"empty group: {stage}, {layer}"

    w = control[f"w_{name}"]
    top = w.nlargest(max(1, round(0.01 * len(w))))

    mean_treated = treated[baseline_variables].mean()
    mean_control = control[baseline_variables].mean()
    observed = control[baseline_variables].notna()
    weighted_sum = control[baseline_variables].mul(w, axis=0).sum()
    mean_weighted = weighted_sum / observed.mul(w, axis=0).sum().replace(0, np.nan)
    sd_treated = full_treated[baseline_variables].std()
    sd_control = full_control[baseline_variables].std()
    sd = np.sqrt((sd_treated**2 + sd_control**2) / 2).replace(0, np.nan)
    part = pd.DataFrame(
        {
            "in_z": [v in Z[stage] for v in baseline_variables],
            "missing_promoted": treated[baseline_variables].isna().mean(),
            "missing_not_promoted": control[baseline_variables].isna().mean(),
            "mean_all_promoted": full_treated[baseline_variables].mean(),
            "mean_promoted": mean_treated,
            "mean_not_promoted": mean_control,
            "mean_not_promoted_weighted": mean_weighted,
            "smd_before": (mean_treated - mean_control) / sd,
            "smd_after": (mean_treated - mean_weighted) / sd,
        }
    )
    smd_z = part.loc[part["in_z"], "smd_after"].abs()
    part.insert(0, "stage", stage)
    part.insert(1, "model", name)
    part.insert(2, "ps_upper_bound", bound)
    part.insert(3, "promoted_2021_05_14", layer)
    part.insert(4, "variable", part.index)
    balance_parts.append(part)

    overlap_rows.append(
        {
            "stage": stage,
            "model": name,
            "ps_upper_bound": bound,
            "promoted_2021_05_14": layer,
            "n_promoted": len(treated),
            "share_promoted_kept": len(treated) / len(full_treated),
            "n_not_promoted": len(control),
            "share_not_promoted_kept": len(control) / len(full_control),
            "weight_sum_over_n_promoted": w.sum() / len(treated),
            "effective_controls": w.sum() ** 2 / (w**2).sum(),
            "max_weight": w.max(),
            "weight_share_top_1_percent": top.sum() / w.sum(),
            "max_abs_smd_z": smd_z.max(),
            "worst_variable_z": smd_z.idxmax(),
            "n_z_abs_smd_above_0.1": (smd_z > 0.1).sum(),
        }
    )

overlap = pd.DataFrame(overlap_rows)
overlap.to_csv(out / "02_overlap_by_upper_bound.csv", index=False)
print("\nOverlap and balance by model and propensity upper bound.")
overlap_all = overlap[overlap["promoted_2021_05_14"] == "all"]
print(overlap_all.drop(columns="promoted_2021_05_14").to_string(index=False))

balance = pd.concat(balance_parts, ignore_index=True)
balance.to_csv(out / "03_balance.csv", index=False)

key_variables = {
    "application, no order": ["promoted_2021_05_14", "account_activated"],
    "ordered, not shipped": [
        "promoted_2021_05_14",
        "account_activated",
        "downpayment_placed",
        "downpayment_cleared",
    ],
}
key_parts = []
for stage, variables in key_variables.items():
    key_parts.append(
        balance[
            (balance["stage"] == stage)
            & (balance["promoted_2021_05_14"] == "all")
            & balance["variable"].isin(variables)
        ]
    )

key_balance = pd.concat(key_parts).drop(
    columns=["promoted_2021_05_14", "missing_promoted", "missing_not_promoted"]
)
key_balance.to_csv(out / "04_key_variable_balance.csv", index=False)
print("\nBalance of the key variables.")
print(key_balance.to_string(index=False))

fig, axes = plt.subplots(4, 3, figsize=(13, 13))
bins = np.linspace(0, 1, 41)
for ax, (stage, name, layer) in zip(axes.flat, product(Z, models, layers)):
    d = dat[(dat["stage"] == stage) & dat["promoted_2021_05_14"].isin(layers[layer])]
    ax.hist(
        [d.loc[d[X] == 0, f"ps_{name}"], d.loc[d[X] == 1, f"ps_{name}"]],
        bins=bins,
        density=True,
        histtype="stepfilled",
        alpha=0.5,
        color=["#c0392b", "#215f9e"],
        label=["Not promoted", "Promoted"],
    )
    ax.set(
        title=f"{stage}, {name}\n05-14 wave: {layer}",
        xlabel="Propensity score",
        ylabel="Density",
    )
axes[0, 0].legend(loc="upper center")
fig.tight_layout()
fig.savefig(out / "05_propensity_scores.png", dpi=150)
plt.close(fig)

scores = dat[
    [
        "customer_id",
        "account_id",
        "stage",
        "fold",
        X,
        "ps_xgboost",
        "ps_logistic",
        "w_xgboost",
        "w_logistic",
    ]
]
scores_sql = str(out / "propensity_scores.parquet").replace("'", "''")
duckdb.connect().execute(
    f"COPY (SELECT * FROM scores) TO '{scores_sql}' (FORMAT PARQUET)"
)
