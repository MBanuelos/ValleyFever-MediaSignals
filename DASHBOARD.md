# Valley Fever forecast dashboard

An interactive page showing walk-forward forecasts for California counties, in two tabs: the 10 counties with the most Valley Fever cases, and the other counties in the project's data. San Mateo and Alameda are left out of every calculation (excluded by request). No other county has mostly missing data, so none is dropped for that reason.

## Open it

- **Online:** https://mbanuelos.github.io/ValleyFever-MediaSignals/ (works once GitHub Pages is turned on for this repo; see the setup note at the bottom).
- **On your computer:** download or clone the repo and double-click `index.html`. It is one self-contained file and needs no install and no internet connection. (Viewing the file on github.com shows its source code, not the page.)

## How to use it

**Tabs.** "Top 10 counties" and "Other counties" sit under the intro. Each tab has the same layout: an overview table, a county picker, one dropdown per feature set and a "Results across counties" section. A note under the tabs says how the group was chosen and which counties were left out.

**Main dashboard (top of each tab)**

- The table ranks the tab's counties by total cases. For each of the seven feature sets it shows the best model, its average RMSE (the forecast error, lower is better) and its skill. County names stay in view when you scroll sideways.
- **Skill** is 1 minus the average RMSE divided by the seasonal naive forecast's average RMSE. 0.20 means 20% less error than repeating the same month last year, 0 means no better, and below 0 means worse. Use skill, not RMSE, to compare counties.
- A dot marks each county's lowest error across the feature sets. The sentence above the table counts how many counties each feature set wins.
- Click a row, or use the **County** dropdown under the table, to choose a county.

**The seven dropdowns: Case history, Environment, Media, Case history + environment, Case history + media, Environment + media, All three**

- Click a heading to open or close it. Each heading's summary line gives that county's best model and average RMSE for that feature set.
- **Horizon buttons** switch between forecasts made 1, 3 and 6 months ahead.
- **Model toggles** show or hide each model: Seasonal naive, No change, Ridge, Random forest, XGBoost, SARIMA, SARIMAX, LSTM. SARIMA appears only under Case history and SARIMAX only under Case history + environment. The best model is tagged "best". At least one model always stays on. Each chart opens with the best model and the no-change baseline. The best model is chosen by RMSE averaged over the 1, 3 and 6 month horizons and stays the same when you change the horizon, so at one horizon another model can score slightly better. Your toggles are kept when you change the horizon and reset when you change county.
- **Chart:** cases per 100,000 per month, 2021 to 2024. The black line is observed. Each colored line is that model's forecast, made the chosen number of months earlier. Hover over the chart, or click it and use the left and right arrow keys, to read exact values for a month.
- **What drives the forecasts:** the top features of the best model that reports importance. Importance was computed only for the original 8 counties, for Environment and Case history + environment. Elsewhere the section says it was not computed.
- **All models:** RMSE and MAE at 1, 3 and 6 months, plus improvement over two baselines. Seasonal naive repeats the rate from the same month last year. No change repeats the latest available rate. Baselines are shown for comparison and are never picked as the best model.

**Results across counties** (below the dropdowns) gives the median skill of every model and feature set, and the pooled comparisons between feature sets with their significance. It is the same on both tabs. It reports the original 8 counties and the other 11 separately, as they were analyzed.

## What the numbers mean

- **Error scale:** RMSE and MAE are in cases per 100,000 per month. Counties with higher rates have larger errors. Before January 2027 the page used a log-change scale, so older RMSE values can't be compared with these.
- Each horizon is the forecast for the single month 1, 3 or 6 months ahead. Errors cover the 48 months from January 2021 to December 2024.
- **Training:** models are retrained at every forecast month on all data since January 2012 that would have been available then. Settings were chosen on 2017 to 2020, and 2021 to 2024 was scored once.
- **Data delays:** case rates are assumed to arrive 1 month late, environmental data 1 month late, wildfire data 2 months late, and media data with no delay. Pesticide data are not used.
- Each feature set contains only what its name says. "Environment" no longer includes case history.
- Media data are one series of articles and tweets chosen by search term, not by location, so every county sees the same media signal.
- Results are predictive and associational, not causal.

## Where the data comes from

The numbers come from the unified study: `configs/env_unified.json` (8 counties) and `configs/env_unified_other11.json` (the other 11). Results notes are in `paper/unified_results_2026-12-30.md` and `paper/other11_results_2026-12-30.md`.

Every chart is drawn from files in `results/media_env_walk_forward/`:

- `top10_*_unified_<set>.csv` and `other_*_unified_<set>.csv`, each as `forecasts`, `metrics` and `feature_importance`. `top10_` is the top-10 tab and `other_` is the other-counties tab. `<set>` is R (case history), E (environment), M (media), or a combination: RE, RM, EM, REM.

The folder still holds these files from the earlier pipeline. The dashboard does not read them, and they do not match what it shows: `top10_best_model_top3.csv`, `other_best_model_top3.csv`, `remaining_counties_best_model_top3.csv`, `diagnostic_history_only_metrics.csv` and `run_meta.json`. The earlier `env_only`, `media_only` and `media_env` result files are in the git history.

## Updating the dashboard

`index.html` is generated. Never edit it by hand, because the next build overwrites it. Change the inputs, then rebuild. Building only reads the saved results and takes a few seconds. Fitting models is the slow part, and it is only needed when the numbers themselves change.

```bash
pip install -r requirements.txt     # once
python build_dashboard.py           # rebuild index.html from the saved results
open index.html                 # check it
```

### What lives where

| File | What it controls |
|:--|:--|
| `dashboard_config.json` | Display names, colors, intro text, and which feature sets are shown and in what order |
| `dashboard_template.html` | Layout, charts, tables, controls and the footer notes |
| `build_dashboard.py` | Reads the results CSVs and fills the template |
| `src/env_forecast/` and `configs/env_unified*.json` | The models and runs that produce the numbers |
| `scripts/env_dashboard_update.py` | Puts the study's results into the dashboard, including the "Results across counties" section |
| `src/media_env_walk_forward.py` | Which counties are excluded (`EXCLUDED_BY_REQUEST`, `MISSING_SHARE_LIMIT`) and how the best model is picked. Its own model runs are no longer shown. |
| `results/media_env_walk_forward/*.csv` | The saved results the dashboard is built from |

The dashboard shows whatever is in the results folder. A model or feature set that is in the CSVs but not in `dashboard_config.json` still appears, with an automatic label and color.

### Common changes

| I want to... | Do this | Time |
|:--|:--|:--|
| Change wording, labels, colors or the intro text | Edit `dashboard_config.json`, then `python build_dashboard.py` | seconds |
| Change layout, add a chart or control, or edit the footer notes | Edit `dashboard_template.html`, then `python build_dashboard.py`. The data is available as `DATA.groups[g].counties[i].sets[key]` with `metrics`, `forecasts`, `features` and `best`. Don't hand-edit the part between the `study-wide` markers: the update script rewrites it. | seconds |
| Load new study results | See "Loading new results" below | minutes |
| Add a field to the data | Add it in the payload in `build_dashboard.py`, then use it in the template | seconds |
| Add a model, a feature set or new months of data | Rerun the study (`scripts/env_run_all.py`, see `CLAUDE.md`), then load the new results | hours |

### Loading new results

The model outputs in `results/env/` are not in git, so this works only on a computer where the study was run.

1. Export the results and the significance tables:

```bash
python scripts/env_export_dashboard.py . --name env_unified
python scripts/env_export_dashboard.py . --name env_unified_other11 --prefix other
python scripts/env_county_sensitivity.py . --name env_unified
python scripts/env_county_sensitivity.py . --name env_unified_other11
```

2. Preview the page without changing the live one. It is written to `results/env/dashboard_preview/index.html`:

```bash
python scripts/env_dashboard_update.py
```

3. Update the live files (the result CSVs, the template's study section and `index.html`):

```bash
python scripts/env_dashboard_update.py --live
```

A new model or feature set also needs an entry in `SETS` or `MODELS` in `scripts/env_dashboard_update.py`, and optionally a name and color in `dashboard_config.json`.

**Don't run `python src/media_env_walk_forward.py combine`.** It belongs to the earlier pipeline, whose result files are no longer in the folder. Don't copy the earlier files back beside the current ones either: their RMSE is on a different scale.

### Safe workflow for any change

1. Work on a branch: `git checkout -b my-change`.
2. Make the change and build as above.
3. Open `index.html`, click through a few counties and every dropdown, and check that the numbers look sensible. Run `python build_dashboard.py --check` to confirm `index.html` matches its inputs.
4. Commit the changed files. `results/` is ignored by git, so add result files by name with `git add -f`.
5. Open a pull request so a teammate can review.

### Automatic check on pull requests

A GitHub workflow (`.github/workflows/check-dashboard.yml`) rebuilds the dashboard in memory on every pull request that touches the dashboard, the code, or the results. It then compares the rebuild with the committed `index.html` and fails if they differ. It only checks. It never changes or commits anything.

If it fails, the committed `index.html` doesn't match the files it's built from. Fix it like this:

```bash
python build_dashboard.py
git add index.html
git commit -m "Rebuild dashboard"
git push
```

If you changed a results CSV, commit it too with `git add -f <file>`. The check only sees committed files, and a rebuilt page that disagrees with the committed CSVs fails. You can run the same check on your own computer with `python build_dashboard.py --check`. Differences in the last few decimals between computers are ignored.

To see the result on GitHub, open the pull request and look at the "Checks" section, or the **Actions** tab. A failed check doesn't block merging unless you turn on branch protection and mark it required. If you do, note that the check only runs when a pull request changes the files listed in the workflow, so a pull request that touches none of them gets no status.

### Good to know

- The first tab covers the 10 counties with the most cases and the second tab covers the rest. The "top10" file names and the `top_counties` call in the code assume 10, so changing that takes some edits.
- To exclude another county, add it to `EXCLUDED_BY_REQUEST` in `src/media_env_walk_forward.py` and rebuild. It disappears from the tabs. The "Results across counties" section needs new significance runs without it. A county is also excluded automatically if more than 50% of its environmental values (2011 to 2024) are missing.

## Setup note: turning on the online link

In the GitHub repo: **Settings**, then **Pages**, then under "Build and deployment" choose **Deploy from a branch**, branch `main`, folder `/ (root)`, and click **Save**. After a minute or two the page is live. The dashboard file is named `index.html` so that the link opens it directly.
