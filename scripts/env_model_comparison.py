"""
Validation-period comparison of the paper model set (configs/env_main.json).

Seed-dependent models (XGBoost, LSTM) are averaged over seeds; deterministic ones are taken as is.
Reports: (1) skill vs seasonal naive, (2) within-family input contrasts (RE vs E, RE vs R; SARIMAX vs
SARIMA), (3) nonlinear test models vs linear baselines on the same inputs. All comparisons are paired
on identical target months with a Diebold-Mariano test; seed agreement is checked for XGBoost/LSTM.

Usage: python scripts/env_model_comparison.py <project_root> [config_name ...] [--period validation|test]
(default config: env_main_val; default period: all targets in the runs)
With several config names, a model's rows from a later name replace that model's rows from earlier names
(e.g. `env_main_val env_main_tuned_val` keeps LR/XGBoost from env_main and tuned SARIMA(X)/LSTM).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("root", type=Path)
parser.add_argument("names", nargs="*", default=["env_main_val"])
parser.add_argument("--period", choices=["validation", "test"])
parser.add_argument("--out", type=Path, help="output folder (default: results/env/main_comparison_<names>[_<period>])")
args = parser.parse_args()
root, names = args.root, args.names
sys.path.insert(0, str(root))
from src.env_forecast.metrics import diebold_mariano  # noqa: E402

p = pd.DataFrame()
for name in names:
    runs = []
    for folder in (root / "results" / "env").glob(f"{name}_*"):
        config = json.loads((folder / "config.json").read_text())
        if config["name"] == name:
            runs.append((len(config["models"]), len(config["counties"]), folder.name, folder, config["seed"]))
    if not runs:
        sys.exit(f"no runs named {name}")
    # largest run first, so a partial rerun of the same seed (e.g. one county) never adds a duplicate forecast
    frames = [pd.read_csv(folder / "predictions.csv").assign(seed=seed, source=name)
              for *_, folder, seed in sorted(runs, key=lambda r: (-r[0], -r[1], r[2]))]
    new = pd.concat(frames, ignore_index=True).drop_duplicates(
        ["model", "feature_set", "seed", "county", "horizon", "target_month"])
    p = pd.concat([p[~p["model"].isin(new["model"].unique())] if len(p) else p, new], ignore_index=True)
if args.period:
    p = p[p["period"] == args.period]
print("source per model:", p.groupby("model")["source"].first().to_dict(), "| period:", args.period or "all",
      "| targets:", p.target_month.min(), "..", p.target_month.max())
SEEDED = {"random_forest", "xgboost", "lstm"}
p = p[p["model"].isin(SEEDED) | (p["seed"] == p["seed"].min())]
print("seeds per model:", p.groupby("model")["seed"].unique().apply(sorted).to_dict())

KEY = ["county", "horizon", "target_month"]
ens = p.groupby(["model", "feature_set", *KEY]).agg(pred=("predicted_rate", "mean"), actual=("actual_rate", "first")).reset_index()
ens = ens.dropna(subset=["pred", "actual"])


def series(model, fs, frame=ens):
    return frame[(frame.model == model) & (frame.feature_set == fs)].set_index(KEY)


def compare(a, b, label):
    """Pair (model, feature_set) a against b per county x horizon on shared targets."""
    joined = series(*a)[["pred", "actual"]].join(series(*b)[["pred"]], rsuffix="_b", how="inner").reset_index()
    rows = []
    for (county, h), g in joined.groupby(["county", "horizon"]):
        g = g.sort_values("target_month")
        la, lb = (g.pred - g.actual) ** 2, (g.pred_b - g.actual) ** 2
        _, pval = diebold_mariano(la.to_numpy(), lb.to_numpy(), int(h))
        change = np.sqrt(la.mean()) / np.sqrt(lb.mean()) - 1
        agree = True
        if a[0] in SEEDED or b[0] in SEEDED:
            signs = []
            for seed in sorted(p.seed.unique()):
                ps = p[p.seed == seed]
                sa = ps[(ps.model == a[0]) & (ps.feature_set == a[1]) & (ps.county == county) & (ps.horizon == h)]
                sb = p[(p.model == b[0]) & (p.feature_set == b[1]) & (p.county == county) & (p.horizon == h)]
                sb = sb[sb.seed == seed] if b[0] in SEEDED else sb
                if len(sa) == 0 or len(sb) == 0:
                    continue
                m = sa.set_index("target_month")[["predicted_rate", "actual_rate"]].join(sb.set_index("target_month")[["predicted_rate"]], rsuffix="_b").dropna()
                ra = np.sqrt(((m.predicted_rate - m.actual_rate) ** 2).mean())
                rb = np.sqrt(((m.predicted_rate_b - m.actual_rate) ** 2).mean())
                signs.append(np.sign(ra / rb - 1))
            agree = bool(signs) and all(s == np.sign(change) for s in signs)
        rows.append({"comparison": label, "county": county, "horizon": h, "n": len(g), "rmse_a": np.sqrt(la.mean()),
                     "rmse_b": np.sqrt(lb.mean()), "rel_change": change, "dm_p": pval, "seeds_agree": agree})
    return pd.DataFrame(rows)


def summarize(table):
    return table.groupby(["comparison", "horizon"]).apply(lambda g: pd.Series({
        "a_better": int((g.rel_change < 0).sum()),
        "a_better_all_seeds": int(((g.rel_change < 0) & g.seeds_agree).sum()),
        "sig_a_better": int(((g.rel_change < 0) & (g.dm_p < 0.05)).sum()),
        "sig_a_worse": int(((g.rel_change > 0) & (g.dm_p < 0.05)).sum()),
        "median_change": g.rel_change.median(),
    }), include_groups=False)


out = root / "results" / "env" / ("main_comparison" if names == ["env_main_val"] else "main_comparison_" + "+".join(names))
out = out.with_name(out.name + f"_{args.period}") if args.period else out
out = args.out or out
out.mkdir(parents=True, exist_ok=True)
pd.set_option("display.width", 220)

# (1) skill vs seasonal naive
ref = series("seasonal_naive", "none")[["pred"]].rename(columns={"pred": "ref"})
skill_rows = []
for (model, fs), g in ens.groupby(["model", "feature_set"]):
    j = g.set_index(KEY).join(ref, how="inner").reset_index()
    for (county, h), c in j.groupby(["county", "horizon"]):
        rm, rr = np.sqrt(((c.pred - c.actual) ** 2).mean()), np.sqrt(((c.ref - c.actual) ** 2).mean())
        skill_rows.append({"model": model, "feature_set": fs, "county": county, "horizon": h, "rmse": rm, "skill": 1 - rm / rr})
skill = pd.DataFrame(skill_rows)
skill.to_csv(out / "skill_vs_seasonal_naive.csv", index=False)
print("\n(1) Median skill vs seasonal naive across counties [counties with positive skill]")
med = skill.pivot_table(index=["model", "feature_set"], columns="horizon", values="skill", aggfunc="median")
pos = skill.assign(p=skill.skill > 0).pivot_table(index=["model", "feature_set"], columns="horizon", values="p", aggfunc="sum")
print((med.round(3).astype(str) + " [" + pos.astype(int).astype(str) + "]").to_string())

# (2) within-family input contrasts and (3) nonlinear vs linear baselines
contrasts = [(("lr", "RE"), ("lr", "E"), "LR: RE vs E"), (("xgboost", "RE"), ("xgboost", "E"), "XGB: RE vs E"),
             (("lstm", "RE"), ("lstm", "E"), "LSTM: RE vs E"), (("lr", "RE"), ("lr", "R"), "LR: RE vs R"),
             (("xgboost", "RE"), ("xgboost", "R"), "XGB: RE vs R"), (("lstm", "RE"), ("lstm", "R"), "LSTM: RE vs R"),
             (("sarimax", "RE"), ("sarima", "R"), "SARIMAX vs SARIMA")]
versus = [((m, fs), ("lr", fs), f"{m.upper()}-{fs} vs LR-{fs}") for m in ("xgboost", "lstm") for fs in ("R", "E", "RE")]
versus += [((m, "RE"), ("sarimax", "RE"), f"{m.upper()}-RE vs SARIMAX") for m in ("xgboost", "lstm")]
versus += [((m, "RE"), ("lr", "R"), f"{m.upper()}-RE vs AR (LR-R)") for m in ("xgboost", "lstm")]
# random forest and media sets (unified study); kept only when both series exist, so earlier studies are unchanged
NAMES = {"lr": "LR", "random_forest": "RF", "xgboost": "XGB", "lstm": "LSTM"}
contrasts += [(("random_forest", a), ("random_forest", b), f"RF: {a} vs {b}") for a, b in (("RE", "E"), ("RE", "R"))]
contrasts += [((m, a), (m, b), f"{NAMES[m]}: {a} vs {b}") for m in NAMES
              for a, b in (("REM", "RE"), ("EM", "E"), ("RM", "R"), ("M", "E"))]
versus += [(("random_forest", fs), ("lr", fs), f"RANDOM_FOREST-{fs} vs LR-{fs}") for fs in ("R", "E", "RE")]
versus += [(("random_forest", "RE"), ("sarimax", "RE"), "RANDOM_FOREST-RE vs SARIMAX"),
           (("random_forest", "RE"), ("lr", "R"), "RANDOM_FOREST-RE vs AR (LR-R)")]
contrasts = [c for c in contrasts if len(series(*c[0])) and len(series(*c[1]))]
versus = [c for c in versus if len(series(*c[0])) and len(series(*c[1]))]
for title, specs, file in (("(2) Within-family input contrasts", contrasts, "input_contrasts"),
                           ("(3) Nonlinear test models vs linear baselines, same inputs", versus, "model_contrasts")):
    table = pd.concat([compare(a, b, label) for a, b, label in specs], ignore_index=True)
    table.to_csv(out / f"{file}.csv", index=False)
    print(f"\n{title} (negative change = first model/input set better; counts out of {p.county.nunique()} counties)")
    print(summarize(table).round(3).unstack("horizon").to_string())
