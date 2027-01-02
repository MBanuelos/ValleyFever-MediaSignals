"""
Does the pooled result hold when noisy counties are left out? Uses saved predictions only (no refitting).

Same statistic, block bootstrap and contrasts as env_pooled_significance.py, recomputed on county subsets.
The groups for the other 11 counties were fixed on 2026-12-30, before that run had produced any results:
  no_data_gaps  : without Merced, Santa Clara, Contra Costa (environmental data missing for 8+ test months)
  no_low_counts : without Solano, Sacramento, Santa Clara (roughly 5 or fewer cases a month in 2017-2020)
  neither       : without any of those five
Holm correction covers all contrasts and horizons within one period and one subset. p-values use
(count + 1) / (draws + 1) per tail, so none is exactly zero.

Usage: python scripts/env_county_sensitivity.py <project_root> [--name env_unified_other11] [--draws 100000]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from env_plots import load  # noqa: E402
from env_pooled_significance import CONTRASTS, EXTRA_CONTRASTS, block_indices, holm, squared_errors  # noqa: E402
from env_study import study_dir  # noqa: E402

GAPS = {"Merced", "Santa Clara", "Contra Costa"}
LOW = {"Solano", "Sacramento", "Santa Clara"}
SUBSETS = {"all": set(), "no_data_gaps": GAPS, "no_low_counts": LOW, "neither": GAPS | LOW}
KEY = ["XGBoost: RE vs E", "RF: RE vs E", "LSTM: RE vs E", "XGBoost: EM vs E", "RF: EM vs E", "XGBoost: REM vs RE", "RF: REM vs RE"]


def county_log_ratios(se_a, se_b, idx, chunk=5000):
    """Observed and bootstrapped log RMSE ratio per county."""
    def ratio(a, b):
        return 0.5 * (np.log(a.mean(axis=-2)) - np.log(b.mean(axis=-2)))
    boot = np.concatenate([ratio(se_a[i], se_b[i]) for i in np.array_split(idx, max(1, len(idx) // chunk))])
    return ratio(se_a, se_b), boot


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path)
    ap.add_argument("--name", default="env_unified_other11")
    ap.add_argument("--blocks", type=int, nargs="+", default=[6, 12])
    ap.add_argument("--draws", type=int, default=100000)
    ap.add_argument("--seed", type=int, default=20261027)
    ap.add_argument("--out", type=Path, help="default: the study folder's pooled_significance/county_sensitivity")
    args = ap.parse_args()
    ens = load(args.root, args.name)
    present = set(zip(ens.model, ens.feature_set))
    contrasts = [c for c in CONTRASTS + EXTRA_CONTRASTS if c[0] in present and c[1] in present]
    rows = []
    for block in args.blocks:
        for period in [p for p in ("validation", "test") if (ens.period == p).any()]:
            for h in (1, 3, 6):
                idx = None
                for a, b, label in contrasts:
                    A, B = squared_errors(ens, *a, period, h), squared_errors(ens, *b, period, h)
                    A, B = A.align(B, join="inner")
                    if A.isna().any().any() or B.isna().any().any():
                        raise ValueError(f"missing forecasts in {label}, {period}, h={h}")
                    if idx is None:
                        idx = block_indices(len(A), block, args.draws, np.random.default_rng([args.seed, block, h]))
                    observed, boot = county_log_ratios(A.to_numpy(), B.to_numpy(), idx)
                    for subset, dropped in SUBSETS.items():
                        keep = ~A.columns.isin(dropped)
                        if subset != "all" and keep.all():
                            continue
                        stat, draws = observed[keep].mean(), boot[:, keep].mean(axis=1)
                        tail = min((draws >= 0).sum(), (draws <= 0).sum())
                        lo, hi = np.percentile(draws, [2.5, 97.5])
                        rows.append(dict(block=block, subset=subset, period=period, horizon=h, comparison=label,
                                         n_counties=int(keep.sum()), pooled_change=np.expm1(stat), ci_low=np.expm1(lo),
                                         ci_high=np.expm1(hi), a_better_counties=int((observed[keep] < 0).sum()),
                                         p_bootstrap=min(1.0, 2 * (tail + 1) / (args.draws + 1))))
    table = pd.DataFrame(rows)
    table["p_holm"] = table.groupby(["block", "subset", "period"])["p_bootstrap"].transform(holm)
    out = args.out or study_dir(args.root, args.name) / "pooled_significance" / "county_sensitivity"
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "county_sensitivity.csv", index=False)

    ids = ["subset", "period", "horizon", "comparison"]
    worst = table.groupby(ids)["p_holm"].max().rename("worst")  # a star needs every block length
    t = table[table.block == args.blocks[0]].merge(worst, on=ids)
    t["cell"] = [f"{100 * r.pooled_change:+.0f}% [{100 * r.ci_low:+.0f},{100 * r.ci_high:+.0f}] "
                 f"{r.a_better_counties}/{r.n_counties}{'*' if r.worst < 0.05 else ''}" for r in t.itertuples()]
    pd.set_option("display.width", 250)
    for period in t.period.unique():
        s = t[(t.period == period) & t.comparison.isin(KEY)]
        print(f"\n{period}: pooled RMSE change (* = Holm p < 0.05 at block lengths {args.blocks})")
        print(s.pivot(index=["comparison", "subset"], columns="horizon", values="cell").to_string())


if __name__ == "__main__":
    main()
