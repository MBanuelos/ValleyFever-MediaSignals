# Valley Fever forecast results

The dashboard shows the unified study: monthly Valley Fever rates for 19 California counties, forecast 1, 3 and 6 months ahead from case history, environmental data, media data, and every combination of the three. `DASHBOARD.md` explains how to use and update the dashboard.

Full results are in `paper/unified_results_2026-12-30.md` (the original 8 counties) and `paper/other11_results_2026-12-30.md` (the other 11).

## Commands
```bash
pip install -r requirements.txt
pip install torch                                # only needed to run the LSTM
python build_dashboard.py                        # rebuild index.html from the saved results (seconds)
python build_dashboard.py --check                # confirm index.html matches its inputs
python scripts/env_run_all.py --config configs/env_unified.json --dry-run            # list the study's runs
python scripts/env_run_all.py --config configs/env_unified.json --validation-only --stages main analysis --n-jobs 8
```
On a 16-core laptop, the last command took about 70 minutes. The full test run took about 20 hours for the 8 counties and about 8 hours for the other 11. To put new results on the dashboard, see "Loading new results" in `DASHBOARD.md`.

**Don't tune models or features on 2021 to 2024.** Both studies are frozen and that period has already been scored.

## Setup
- **Target:** cases per 100,000 per month. Horizon h is the single month h months ahead, with a separate model for each horizon.
- **Training:** models are retrained at every forecast month on all data since January 2012 that would have been available then. Data from 2011 supply lagged inputs only.
- **Periods:** 2017 to 2020 for choosing settings, and 2021 to 2024 for testing (48 months, scored once).
- **Data delays:** case rates 1 month, environmental data 1 month, wildfire 2 months, media none. Scaling and filling of missing values use training data only.
- **Feature sets:** R, E, M, RE, RM, EM, REM.
  - R (case history): the last 12 available monthly rates and the rate from the same month last year.
  - E (environment): precipitation, weather, air quality and wildfire. Pesticide data are left out because they are released about two years late.
  - M (media): nine news and Twitter measures. Articles and tweets were chosen by search term, not by location, so every county gets the same values.
- **Models:** Ridge, SARIMA (R only), SARIMAX (RE only), random forest, XGBoost and LSTM. Random forest, XGBoost and LSTM forecasts are averages over three random seeds.
  - SARIMA and SARIMAX orders were chosen for each county by AIC. LSTM and random forest settings were tuned on the original 8 counties and reused for the other 11.
- **Baselines on the dashboard:** seasonal naive (the rate from the same month last year) and no change (the latest available rate). Baselines are never picked as the best model. Climatology (the average for that calendar month) appears only under "Results across counties".
- **Best model:** lowest RMSE averaged over the three horizons, on the test months.
- **Skill:** 1 minus RMSE divided by the seasonal naive RMSE. Above 0 is better than repeating the same month last year.
- **Counties:** the 10 with the most cases (2011 to 2024) form the first tab and the other 9 form the second. San Mateo and Alameda are excluded by request.

## Result files
`results/media_env_walk_forward/` holds `top10_*` and `other_*` files for each feature set, named `<tab>_<metrics|forecasts|feature_importance>_unified_<set>.csv`. Errors are in cases per 100,000. `results/` is ignored by git, so add new files with `git add -f`.

## Earlier pipeline
Until January 2027 the dashboard showed results from `src/media_env_walk_forward.py`. That pipeline predicted the log change in rates with a rolling 10-year window, and assumed all data were available immediately. Its RMSE values are on a different scale and can't be compared with the current ones.

- Its result files (`env_only`, `media_only`, `media_env`) are in the git history.
- The dashboard still uses that file for the list of counties and for picking the best model, so don't delete it.
- **Don't run its `combine` command on the results folder.** It expects the earlier files.
- These files in the results folder are left over from it and are not shown: `top10_best_model_top3.csv`, `other_best_model_top3.csv`, `remaining_counties_best_model_top3.csv`, `diagnostic_history_only_metrics.csv` and `run_meta.json`.
