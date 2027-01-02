"""
Update the dashboard from the unified study (all 19 counties), or preview the update first.

Reads the exports of env_unified (8 counties) and env_unified_other11 (11 counties), regroups them into the
dashboard's two tabs (top 10 by cases, other counties), rewrites the "Results across counties" section of the
template, and builds the page with build_dashboard.py.

Default: writes only to results/env/dashboard_preview/ (results/, template.html, index.html).
--live:  writes the CSVs to results/media_env_walk_forward/, updates that section of dashboard_template.html, and
         rebuilds index.html. All other wording and layout is edited by hand in dashboard_template.html and
         dashboard_config.json.

Run first:
  python scripts/env_export_dashboard.py . --name env_unified
  python scripts/env_export_dashboard.py . --name env_unified_other11 --prefix other
  python scripts/env_county_sensitivity.py . --name env_unified
  python scripts/env_county_sensitivity.py . --name env_unified_other11
Usage: python scripts/env_dashboard_update.py [project_root] [--live]
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("root", nargs="?", default=".")
ap.add_argument("--live", action="store_true", help="update the live dashboard files instead of the preview")
ARGS = ap.parse_args()
ROOT = Path(ARGS.root).resolve()
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
import build_dashboard as bd  # noqa: E402

STUDIES = {"env_unified": ("top10", "Original 8 counties"), "env_unified_other11": ("other", "Other 11 counties")}
SETS = {"R": "Case history", "E": "Environment", "M": "Media", "RE": "Case history + environment",
        "RM": "Case history + media", "EM": "Environment + media", "REM": "All three"}
KINDS = ("metrics", "forecasts", "feature_importance")
MODELS = {"xgboost": "XGBoost", "random_forest": "Random forest", "lstm": "LSTM", "lr": "Ridge", "sarima": "SARIMA",
          "sarimax": "SARIMAX", "climatology": "Climatology"}
MARKERS = ("<!-- study-wide:start (written by scripts/env_dashboard_update.py) -->", "<!-- study-wide:end -->")


def export_dir(name):
    return ROOT / "results" / "env" / "studies" / name / "dashboard_export"


def write_results(out):
    out.mkdir(parents=True, exist_ok=True)
    top, other = bd.w.top_counties(ROOT / "data")
    seen = set()
    for s in SETS:
        for kind in KINDS:
            t = pd.concat([d for name, (prefix, _) in STUDIES.items()
                           if len(d := pd.read_csv(export_dir(name) / f"{prefix}_{kind}_unified_{s}.csv"))] or
                          [pd.read_csv(export_dir("env_unified") / f"top10_{kind}_unified_{s}.csv")])
            seen |= set(t.county)
            for tab, counties in (("top10", top), ("other", other)):
                t[t.county.isin(counties)].to_csv(out / f"{tab}_{kind}_unified_{s}.csv", index=False)
    if seen != set(top) | set(other):
        raise ValueError(f"county mismatch: {seen ^ (set(top) | set(other))}")


def signed(x):
    return ("&minus;" if round(x) < 0 else "+" if round(x) > 0 else "") + f"{abs(x):.0f}%"


def study_section():
    """Static HTML: median skill and pooled comparisons for each county group (test period)."""
    parts = []
    for name, (_, title) in STUDIES.items():
        base = ROOT / "results" / "env" / "studies" / name
        s = pd.read_csv(base / f"main_comparison_{name}_test" / "skill_vs_seasonal_naive.csv")
        g = s.groupby(["model", "feature_set", "horizon"]).skill
        med, pos, n = g.median(), g.apply(lambda v: int((v > 0).sum())), s.county.nunique()
        rows = ""
        for fs, label in [*SETS.items(), ("none", "Calendar month average only")]:
            for m, mlabel in MODELS.items():
                if (m, fs, 1) in med.index:
                    cells = "".join(f"<td>{med[m, fs, h]:.2f} ({pos[m, fs, h]})</td>".replace("-0.00", "0.00").replace("<td>-", "<td>&minus;")
                                    for h in (1, 3, 6))
                    rows += f'<tr><td class="l">{label}</td><td class="l">{mlabel}</td>{cells}</tr>'
        head = "".join(f"<th>{h} mo</th>" for h in (1, 3, 6))
        parts.append(f'<h3>{title}: median skill</h3><table class="metrics"><thead><tr><th class="l">Inputs</th><th class="l">Model</th>{head}</tr></thead><tbody>{rows}</tbody></table>')

        c = pd.read_csv(base / "pooled_significance" / "county_sensitivity" / "county_sensitivity.csv")
        c = c[(c.subset == "all") & (c.period == "test")]
        worst = c.groupby(["comparison", "horizon"]).p_holm.max()
        c = c[c.block == 6].set_index(["comparison", "horizon"])
        rows = ""
        for comp in c.index.get_level_values(0).unique():
            label = comp.replace("RF", "Random forest").replace("LR", "Ridge")
            cells = ""
            for h in (1, 3, 6):
                r = c.loc[(comp, h)]
                star = " *" if worst[comp, h] < 0.05 else ""
                cells += f"<td>{signed(100 * r.pooled_change)} ({int(r.a_better_counties)}/{n}){star}</td>"
            rows += f'<tr><td class="l">{label}</td>{cells}</tr>'
        parts.append(f'<h3 style="margin-top:22px">{title}: change in error, first option vs second</h3><table class="metrics"><thead><tr><th class="l">Comparison</th>{head}</tr></thead><tbody>{rows}</tbody></table>')
    notes = ("R = case history, E = environment, M = media. <b>Skill</b> is 1 minus RMSE divided by the seasonal naive RMSE: above 0 beats "
             "\"same month last year\". The number of counties with positive skill is in parentheses. <b>Change in error</b> is the average "
             "(geometric mean) RMSE ratio over counties, and negative means the first option is better; the counties where it is better are in "
             "parentheses. * = significant after correcting for all 84 tests in that group (100,000 block-bootstrap samples, 6- and 12-month "
             "blocks). AR(12) is Ridge on case history. The two groups were analyzed separately, and they differ from the two tabs: "
             "Riverside and San Joaquin are in the top-10 tab but belong to the other 11 here.")
    body = f'<div>{parts[0]}</div><div>{parts[2]}</div><div>{parts[1]}</div><div>{parts[3]}</div>'
    return ('<details class="set" id="study-wide"><summary><span class="st">Results across counties</span><span class="ss">Median skill and '
            'model comparisons, test period 2021 to 2024</span></summary><div style="padding:18px 22px 22px">'
            f'<p class="note">{notes}</p><div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,640px),1fr));gap:28px;overflow-x:auto">'
            f'{body}</div></div></details>')


def with_study_section(template):
    """The template with the text between the two markers replaced by the current results."""
    start, end = MARKERS
    if template.count(start) != 1 or template.count(end) != 1:
        raise ValueError("dashboard_template.html must contain each study-wide marker exactly once")
    head, rest = template.split(start)
    return head + start + "\n  " + study_section() + "\n  " + end + rest.split(end)[1]


def main():
    live = ROOT / "dashboard_template.html"
    out = ROOT / "results" / "env" / "dashboard_preview"
    results, template, page = out / "results", out / "template.html", out / "index.html"
    if ARGS.live:
        results, template, page = ROOT / "results" / "media_env_walk_forward", live, ROOT / "index.html"
    write_results(results)
    template.write_text(with_study_section(live.read_text()))
    bd.build(ROOT / "data", results, template, ROOT / "dashboard_config.json", page)


if __name__ == "__main__":
    main()
