"""
Export a study's test-period results (the frozen study by default, or e.g. --name env_unified) in the
dashboard's CSV format.

The dashboard (build_dashboard.py, owned by the media team) reads
`<prefix>_{metrics,forecasts,feature_importance}_<feature_set>.csv` from one results folder and
shows one dropdown per feature set. This script writes those three files for each of the
environmental study's feature sets (R, E, RE) to a SEPARATE folder, so nothing on the live
dashboard changes until someone deliberately copies the files into
`results/media_env_walk_forward/` and rebuilds. It never touches the media team's files.

Not ready to publish yet: the two pipelines still differ (target, horizon definition, data delays,
counties). See the README written next to the output. Decide those with the team first.

What is exported
  * Test period only (targets 2021-01..2024-12), from the frozen configuration env_main_tuned.
  * Predictions averaged over the available seeds (42-44 for XGBoost and the LSTM; the other
    models are deterministic).
  * Feature sets become dashboard keys `env_R`, `env_E`, `env_RE` (frozen study) or `unified_<set>` for
    another study, e.g. `unified_REM`. Each also gets the two
    dashboard baselines: seasonal naive (from the frozen run) and no change (the last case rate
    available at the forecast origin, i.e. respecting the case-data delay).
  * Frozen study: `rmse` / `mae` are on the log(1 + rate) scale. For a forecast of one month this equals
    the error of the predicted log change, the dashboard's scale, because the starting value cancels.
    Other studies (e.g. env_unified): `rmse` / `mae` are on the rate scale, as agreed for the unified
    study (--error-scale overrides). `rate_rmse` / `rate_mae` are always on the rate scale.
  * Horizon h is the forecast for month t+h only. The dashboard's horizon-h metrics instead
    average months t+1..t+h, so its 3- and 6-month numbers are not directly comparable.
  * Feature importance: pooled permutation importance (variable level) from the PFI runs,
    test period, averaged over horizons and seeds: RMSE after permuting / RMSE before - 1.

Usage:
  python scripts/env_export_dashboard.py <project_root> [--name env_main_tuned] [--out results/env/dashboard_export]
(--name is the study's base config name; its runs are found by config name, see scripts/env_study.py)
"""
import argparse
import json
from pathlib import Path

import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from env_study import FROZEN, run_name, study_dir  # noqa: E402

FEATURE_SETS = ("R", "E", "RE", "M", "EM", "RM", "REM")  # exported when present
SEEDED = ["random_forest", "xgboost", "lstm"]
CASE_GROUP = "case_history"          # PFI group name for the case-history inputs
CASE_LABEL = "AR: recent log-change"  # dashboard label/kind for case history


def _rmse(e):
    return float(np.sqrt(np.mean(np.square(e)))) if len(e) else np.nan


def runs_named(env_dir, name, needed="predictions.csv"):
    """(folder, config) of every finished run whose config name is exactly `name`."""
    found = []
    for folder in sorted(env_dir.glob(f"{name}_*")):
        if (folder / "config.json").exists() and (folder / needed).exists():
            config = json.loads((folder / "config.json").read_text())
            if config["name"] == name:
                found.append((folder, config))
    return found


def main_runs(env_dir, name):
    """The first seed's full run (most models, then most counties) and the other seeds' runs."""
    runs = runs_named(env_dir, name)
    if not runs:
        raise SystemExit(f"no runs named {name} under {env_dir}")
    first = min(config["seed"] for _, config in runs)
    primary = max((r for r in runs if r[1]["seed"] == first), key=lambda r: (len(r[1]["models"]), len(r[1]["counties"])))
    return primary, [folder for folder, config in runs if config["seed"] != first]


def load_predictions(primary, extra, test_start):
    frames = [pd.read_csv(primary / "predictions.csv")]
    for folder in extra:  # other seeds: only the seed-dependent models
        p = pd.read_csv(folder / "predictions.csv")
        frames.append(p[p.model.isin(SEEDED)])
    p = pd.concat(frames, ignore_index=True)
    p = p[pd.PeriodIndex(p.target_month, freq="M") >= test_start]
    keys = ["county", "model", "feature_set", "horizon", "forecast_origin", "target_month", "rate_info_cutoff"]
    return p.groupby(keys, as_index=False).agg(actual_rate=("actual_rate", "first"),
                                               pred_rate=("predicted_rate", "mean"),
                                               n_seeds=("seed", "nunique"))


def no_change(preds, primary):
    """Last case rate available at each origin (the month at rate_info_cutoff)."""
    allp = pd.read_csv(primary / "predictions.csv", usecols=["county", "target_month", "actual_rate"])
    rates = allp.drop_duplicates(["county", "target_month"]).set_index(["county", "target_month"])["actual_rate"]
    base = preds[preds.model == "seasonal_naive"].copy()
    idx = pd.MultiIndex.from_arrays([base.county, base.rate_info_cutoff])
    base["pred_rate"] = rates.reindex(idx).to_numpy()
    if base.pred_rate.isna().any():
        missing = base.loc[base.pred_rate.isna(), ["county", "rate_info_cutoff"]].drop_duplicates()
        raise ValueError(f"No observed rate for some no-change origins:\n{missing}")
    base["model"] = "no_change"
    return base


def metrics_table(fc, scale="log"):
    """Per county/set/model/horizon errors. `rmse`/`mae` (which the dashboard ranks models by) are on the
    log(1 + rate) scale for scale="log", or equal to rate_rmse/rate_mae for scale="rate"."""
    rows = []
    for (county, fs, model, h), g in fc.groupby(["county", "feature_set", "model", "horizon"]):
        log_err = np.log1p(g.pred_rate.clip(lower=0)) - np.log1p(g.actual_rate)
        rate_err = g.pred_rate - g.actual_rate
        err = rate_err if scale == "rate" else log_err
        rows.append(dict(county=county, feature_set=fs, model=model, horizon=h,
                         n_windows=len(g), n_forecasts=len(g),
                         rmse=_rmse(err), mae=float(err.abs().mean()),
                         avg_window_rmse=float(err.abs().mean()), avg_window_mae=float(err.abs().mean()),
                         rate_rmse=_rmse(rate_err), rate_mae=float(rate_err.abs().mean())))
    m = pd.DataFrame(rows)
    keys = ["county", "feature_set", "horizon"]
    for base, prefix in (("seasonal_naive", "pct_improve"), ("no_change", "pct_vs_nochange")):
        b = m[m.model == base][keys + ["rmse", "mae"]].rename(columns={"rmse": "_br", "mae": "_bm"})
        m = m.merge(b, on=keys, how="left")
        m[f"{prefix}_rmse"] = (m._br - m.rmse) / m._br * 100.0
        m[f"{prefix}_mae"] = (m._bm - m.mae) / m._bm * 100.0
        m = m.drop(columns=["_br", "_bm"])
    return m.sort_values(["county", "horizon", "rmse"]).reset_index(drop=True)


def importance_table(pfi_runs, key_prefix="env"):
    paths = [folder / "importance.csv" for folder, _ in pfi_runs]
    cols = ["county", "feature_set", "model", "feature", "importance"]
    if not paths:
        return pd.DataFrame(columns=cols)
    imp = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    imp = imp[(imp.period == "test") & ((imp.level == "variable") | (imp.group == CASE_GROUP))]
    imp = imp.drop_duplicates(["county", "model", "feature_set", "horizon", "target_month", "seed", "group"])
    imp["base_sq_error"] = (imp.predicted_rate - imp.actual_rate) ** 2
    g = (imp.groupby(["county", "model", "feature_set", "horizon", "seed", "group"])
         [["permuted_sq_error", "base_sq_error"]].mean())
    g["importance"] = np.sqrt(g.permuted_sq_error / g.base_sq_error) - 1.0   # RMSE ratio - 1, as in the paper
    out = g.groupby(["county", "model", "feature_set", "group"])["importance"].mean().reset_index()
    out = out.rename(columns={"group": "feature"})
    out["feature"] = out.feature.replace({CASE_GROUP: CASE_LABEL})
    out["feature_set"] = f"{key_prefix}_" + out.feature_set
    return out[cols]


SCALE_NOTE = {
    "log": ("`rmse`/`mae` are on the log(1 + rate) scale so that\n"
            "  they match the dashboard's log-change scale for single-month forecasts."),
    "rate": ("`rmse`/`mae` are on the rate scale (cases per 100,000),\n"
             "  as in the paper tables, so the dashboard picks best models the same way. Only replace the\n"
             "  dashboard's old sets with these, never mix them, since the old sets' `rmse` is on the log scale."),
}

README = """# Environmental results in dashboard format (not published)

Written by `scripts/env_export_dashboard.py` from the `{name}` test-period results.
These files are NOT read by the live dashboard. To try them on the dashboard locally:

1. Copy the `{prefix}_*_{key_prefix}_*.csv` files into `results/media_env_walk_forward/`.
2. Run `python build_dashboard.py` and open `dashboard.html`. One new dropdown appears per feature set:
   {keys}.
3. Do not commit the copied files or the rebuilt dashboard until the team has agreed on the points below.

Differences from the dashboard's own runs, to settle with the team first:

- **Horizon.** Here, horizon h is the forecast for month t+h only. The dashboard averages months t+1..t+h,
  so its 3- and 6-month errors include easier, shorter-range months.
- **Target and error scale.** These models predict the rate itself. {scale_note}
- **Data delays.** These forecasts respect a 1-month case delay and 1-2 month environmental delays.
  The dashboard's runs assume all data are available at the forecast month.
- **Case history.** The dashboard's own sets include case history, so its "Environment" set corresponds to
  `RE` here (not `E`) and its "Media + environment" set to `REM`.
- **Counties and period.** {n_counties} counties, targets {test_start} to {last_target} (the dashboard starts at 2021-02).
- **Feature importance** is permutation importance (relative increase in RMSE), not the
  models' built-in importances, so its values are on a different scale.

Source runs: {sources}
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path)
    ap.add_argument("--name", default=FROZEN, help="base config name of the study (default: the frozen study)")
    ap.add_argument("--out", type=Path, default=None,
                    help="default: results/env/dashboard_export (frozen study) or results/env/studies/<name>/dashboard_export")
    ap.add_argument("--key-prefix", default=None,
                    help="dashboard feature-set key prefix (default: env for the frozen study, unified otherwise)")
    ap.add_argument("--error-scale", choices=["log", "rate"], default=None,
                    help="scale of the rmse/mae columns the dashboard ranks by (default: log for the frozen study, "
                         "rate otherwise, as agreed for the unified study)")
    ap.add_argument("--prefix", default="top10", help="dashboard county group: top10 or other")
    args = ap.parse_args()

    env_dir = args.root / "results" / "env"
    out = args.out or study_dir(args.root, args.name) / "dashboard_export"
    key_prefix = args.key_prefix or ("env" if args.name == FROZEN else "unified")
    scale = args.error_scale or ("log" if args.name == FROZEN else "rate")
    if out.resolve() == (args.root / "results" / "media_env_walk_forward").resolve():
        raise SystemExit("Refusing to write into the media team's results folder; copy the files in by hand.")
    out.mkdir(parents=True, exist_ok=True)

    (primary, config), extra = main_runs(env_dir, args.name)
    if config.get("test_start", config.get("confirmation_start")) is None:
        raise SystemExit("the study has no test period (test_start is null)")
    test_start = pd.Period(config.get("test_start", config.get("confirmation_start")), "M")
    pfi_runs = runs_named(env_dir, run_name(args.name, "pfi"), needed="importance.csv")
    preds = load_predictions(primary, extra, test_start)
    if preds.empty:
        raise SystemExit(f"no test-period forecasts in {primary.name}; run the study with --test first")
    nc = no_change(preds, primary)
    imp = importance_table(pfi_runs, key_prefix)
    fc_cols = ["county", "feature_set", "model", "horizon", "target", "actual_rate", "pred_rate"]

    feature_sets = [fs for fs in FEATURE_SETS if (preds.feature_set == fs).any()]
    for fs in feature_sets:
        key = f"{key_prefix}_{fs}"
        fc = pd.concat([preds[preds.feature_set == fs], preds[preds.model == "seasonal_naive"], nc])
        fc = fc.assign(feature_set=key, target=fc.target_month)
        fc[fc_cols].sort_values(fc_cols[:5]).to_csv(out / f"{args.prefix}_forecasts_{key}.csv", index=False)
        metrics_table(fc, scale).to_csv(out / f"{args.prefix}_metrics_{key}.csv", index=False)
        imp[imp.feature_set == key].to_csv(out / f"{args.prefix}_feature_importance_{key}.csv", index=False)

    sources = [primary.name, *[folder.name for folder in extra], *[folder.name for folder, _ in pfi_runs]]
    readme = README.format(sources=", ".join(sources), name=args.name, n_counties=preds.county.nunique(),
                           test_start=test_start, last_target=preds.target_month.max(), prefix=args.prefix,
                           key_prefix=key_prefix, scale_note=SCALE_NOTE[scale], keys=", ".join(f"`{key_prefix}_{f}`" for f in feature_sets))
    (out / "README.md").write_text(readme, encoding="utf-8")
    (out / "export_meta.json").write_text(json.dumps(dict(sources=sources, test_start=str(test_start),
                                                          feature_sets=[f"{key_prefix}_{f}" for f in feature_sets], error_scale=scale),
                                                     indent=2), encoding="utf-8")
    print(f"Wrote {3 * len(feature_sets)} CSVs and a README to {out}")


if __name__ == "__main__":
    main()
