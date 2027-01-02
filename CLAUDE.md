# CLAUDE.md — ValleyFever-MediaSignals

UChicago DSI Valley Fever project. This repo holds two strands: the **media-signal** work (teammates) and the **environmental forecasting** work (Austin). These notes are for Claude and anyone else working on the environmental side.

## Ownership

- **Environmental forecasting (Austin):**
  - `src/env_forecast/`
  - `notebooks/env_*.ipynb`
  - `src/county_env_data_processing.py`
  - `src/utils.py`
  - `scripts/env_*.py`
  - env configs in `configs/`
  - env tests in `tests/`
  - `paper/`
- **Media signals and dashboard (teammates):**
  - `src/fucntions.py` / `functions.py`
  - `src/numpy_lstm.py`
  - files with "media" in the name
  - `build_dashboard.py`, `dashboard*.html`, `dashboard_config.json`, `DASHBOARD.md`
- **Shared or unclear:** `src/data_validation.py`.
- Don't edit another person's files without asking them; integrate through new files or adapters instead.
- `main` is the PR base.

## Study design (fixed)

- **Task:** monthly Valley Fever rate (`rate_per_100k`), 8 California counties, direct forecasts at 1, 3 and 6 months ahead.
- **Evaluation:** rolling origin. Retrain at every forecast month on a 120-month window, with strict information cutoffs:
  - case rates are available after 1 month;
  - environmental data after 1–2 months, per group.
  - Preprocessing (scaling, imputation) is fit on training rows only.
- **Periods:**
  - **Validation 2017–2020:** all tuning and feature decisions.
  - **Test 2021–2024:** scored once after freezing.
  - The config field is `test_start` (the old name `confirmation_start` is still accepted).
- **Frozen configuration:**
  - `configs/env_main_tuned.json`, experiment ID `env_main_tuned_753eb46c`, seeds 42–44.
  - The freeze record is `results/env/test_freeze.json`.
  - **Do not re-tune models or features on 2021–2024.** Any new analysis of the test period is descriptive and must not feed back into model choice.
- **Model set (from the PI):**
  - Baselines: AR (= LR on case history, AR(12)) and SARIMAX.
  - Test models: XGBoost and LSTM, each with feature sets R (case history), E (environment only) and RE (both).
  - Seasonal naive and climatology stay as zero-cost reference benchmarks. Climatology is the fair benchmark for E.
  - Ridge/OLS are diagnostics, not paper models.
  - SARIMAX always includes case history, so it has no E variant.
- **Key contrast: RE vs E.** RE vs R is secondary. Forecasting without recent cases (E) matters because case-data availability is uncertain.

### Environmental variable groups (`env_main_tuned`)

| Group | Variables | Delay (months) | Features |
|---|---|---|---|
| precipitation | `Precipitation` | 1 | lags 0–2; 6- and 12-month means |
| weather | `Avg Rel Hum (%)`, `Avg Wind Speed (mph)`, `Wind Run (miles)`, `windeventcount`, `Avg Soil Temp (F)` | 1 | lags 0–2 |
| air_quality | `AQI_PM25`, `AQI_PM10` | 1 | lags 0–2 |
| wildfire | `FIRE_Acres_Burned` | 2 | lags 0–2 |

`windeventcount` was created by the PI. It counts months with wind events (roughly, high wind speed and wind run), but the exact definition is not recorded in this repo; `src/county_env_data_processing.py` only reads it in. It is zero in 81–95% of months in Orange, San Diego, San Luis Obispo and Tulare. Confirm the definition with the PI before describing it in the paper.

Pesticide (fungicide/rodenticide, CDPR PUR) data is excluded from the main model. It is released 24–35 months late and adds nothing to RE; see `paper/pesticide_test_2026-10-26.md`.

## Unified study with the media team (agreed 2026-11-29, test run finished 2026-11-30)

- **Status:** frozen as `env_unified_d3adba67` (commit `6367ffe`; freeze record `results/env/studies/env_unified/test_freeze.json`). The 8-county test period has been scored once. **Do not re-tune on 2021–2024.** Results: `paper/unified_results_2026-12-30.md`.
- **Other 11 counties:** also frozen and tested once, on 2026-12-30, as `env_unified_other11_378549df` (config `configs/env_unified_other11.json`, commit `c4c5618`). The same no-re-tuning rule applies. Results: `paper/other11_results_2026-12-30.md`.

- **Config:** `configs/env_unified.json` (name `env_unified`), extending the frozen config. This is a new study: nothing from `env_main_tuned` is reused, and it gets its own freeze record. The October results become the earlier "longer history" analysis.
- **Data and window:**
  - Every model uses data from 2011-01 only, when media data start.
  - Training starts 2012-01, the first month with complete inputs; 2011 supplies lagged inputs only.
  - Expanding window: each forecast trains on everything from 2012-01 to its information cutoff (48 rows at the first 6-month validation forecast, about 143 by 2024).
- **Unchanged from the frozen study:**
  - target `rate_per_100k`;
  - case delay 1 month (sensitivity 0 and 3);
  - environmental delays 1–2 months, the same features, rate lags 0–11 plus same month last year;
  - validation 2017–2020, test 2021–2024 scored once after freezing;
  - seeds 42–44, XGBoost with 300 trees, learning rate 0.05, depth 2.
- **New in the unified study:**
  - **Media:** 9 news and Twitter columns (`data/interim/Media_per_county.csv`), used at the forecast month (delay 0), lags 0–2. The signal is one shared series, the same for every county; articles and tweets were selected by search term, not by location, so it is not limited to California. Missing months are set to 0 for counts and carried forward for the other columns.
  - **Feature sets:** R, E, RE, M, EM, RM, REM. Jules: EM and REM. Zion: M and RM.
  - **Models:** seasonal naive, climatology, Ridge (`lr`: ridge with in-window CV; on R it is AR(12)), SARIMA, SARIMAX, random forest, XGBoost, LSTM.
  - **Pesticide:** excluded from the main runs. The variant `configs/variants/pesticide_at_forecast_month.json` adds it at the forecast month; this is a "what if timely" check only.
- **Counties:** the original 8 and the other 11 are run and pooled separately. Never San Mateo or Alameda.
- **Significance:** pooled change with block bootstrap and Holm for headline claims; skill vs seasonal naive in tables; Diebold–Mariano per county as support.
- **Tuned on validation (2017–2020):**
  - SARIMA/SARIMAX: one order per county, by mean AIC.
  - LSTM: lookback 24, hidden size 32, dropout 0.3, learning rate 0.003.
  - Random forest: no depth limit, `min_samples_leaf` 2, `max_features` 0.33.

## Terminology

- Say **"environmental feature"**, not "covariate".
- For sets of variables, say **"variable groups"** or "groups of environmental variables", not "family". The config key is still `env_families`.
- **Skill** = 1 − RMSE / RMSE(seasonal naive); above 0 means better than "same month last year".
- **Pooled change** = geometric mean across counties of the RMSE ratio, minus 1.

## Running

Use the `.venv313` environment.

```bash
.venv313/Scripts/python.exe -m pytest tests -q                                                   # ~2–8 min, 97 tests
.venv313/Scripts/python.exe -m src.env_forecast.run --config configs/env_main_tuned.json --validation-only --n-jobs 8
.venv313/Scripts/python.exe -m src.env_forecast.run --config <config> --seed 43 --case-lag 3 --n-jobs 8
.venv313/Scripts/python.exe scripts/env_model_comparison.py . env_main_tuned --period test     # comparison tables
.venv313/Scripts/python.exe scripts/env_pooled_significance.py .                             # pooled bootstrap + Holm
.venv313/Scripts/python.exe scripts/env_importance_analysis.py .                             # ablation, PFI, case delay; figs 4-6
.venv313/Scripts/python.exe scripts/env_plots.py .                                           # figs 1-3
.venv313/Scripts/python.exe scripts/env_weather_split_analysis.py .                          # weather subgroup ablation + PFI
.venv313/Scripts/python.exe scripts/env_run_all.py --dry-run                                 # every run + analysis of a study, one command
.venv313/Scripts/python.exe scripts/env_run_all.py --config configs/<new>.json --validation-only --n-jobs 8
```

- **`env_run_all.py`** reruns a whole study from one base config: main runs (seeds 42–44), case delays 0 and 3, `configs/ablation/*`, `configs/importance/*`, then all analyses.
  - Runs that already exist are skipped. For the frozen study all 39 runs map to the existing folders.
  - For a new base config, use `--validation-only` until the team agrees on it. Then `--test` scores 2021–2024 once, after writing a freeze record.
  - Run names and output folders are set in `scripts/env_study.py`. Other studies write to `results/env/studies/<name>/`.
  - The `variants` stage (`configs/variants/*`, e.g. pesticide at the forecast month) runs for any study except the frozen one.

- **Unified study workflow** (`configs/env_unified.json`, 8 counties; steps 1–3 are done; times are from the actual run, `--n-jobs 8`):
  1. **Tune on validation** (1.5 h). Copy the chosen values into the config:
     - `env_tune_val.py sarima-orders` (<1 min);
     - `lstm-grid --stage 1`, then `--stage 2` (~52 min);
     - `rf-grid` (~38 min).
     Always pass `--out results/env/studies/env_unified/tuning`.
  2. **Validation runs:** `env_run_all.py --config configs/env_unified.json --validation-only --stages main analysis` (70 min).
  3. **Freeze and test once:** commit, then `env_run_all.py --config configs/env_unified.json --test` (all stages, ~20 h). A second terminal with disjoint `--stages` (e.g. `pfi variants`) helps only a little: the laptop has 16 cores, but only 6 are full-speed.
  4. **Other 11 counties** (done, about 8 h with `--n-jobs 11`): `env_run_all.py --config configs/env_unified_other11.json --test --stages main variants --n-jobs 11`, then `env_county_sensitivity.py . --name env_unified_other11` (100,000 draws, both block lengths, with and without noisy counties). Only the SARIMA orders are new; LSTM and random-forest settings are reused.
- **Run times (8 counties, tuned settings):** a main run takes about 1–1.5 h, a case-delay run about 1 h, and an ablation run about 20–35 min.

- Each run writes `results/env/<name>_<hash>/`, containing:
  - `predictions.csv`, `metrics.csv`, `contrasts.csv`, `config.json`, `provenance.json`;
  - `importance.csv` when `importance_draws > 0`.
- The hash covers the full config, so an unchanged config reproduces the same folder.
- A run takes about 11–12 minutes for 8 counties with XGBoost and the LSTM and `--n-jobs 8`. PFI runs take about 14 minutes per seed.
- Harness details are in `src/env_forecast/README.md`.

## Key layout

- `src/env_forecast/`:
  - `config.py`, `harness.py` (rolling loop), `features.py`, `models.py`, `lstm.py`, `importance.py` (permutation importance), `run.py` (CLI)
- `configs/`:
  - `env_main.json` → `env_main_tuned.json` (frozen)
  - `ablation/no_<group>.json` (groups and weather subgroups: `no_humidity`, `no_wind`, `no_wind_events`, `no_soil_temp`)
  - `importance/env_main_tuned_pfi.json`, `importance/pfi_weather_split.json` (extends the helper `_weather_split_base.json`, which is not run on its own)
  - `pesticide/`
- Figures:
  - `results/env/figures/` (figs 1–3)
  - `results/env/importance/` (figs 4–6 and tables)
  - `results/env/importance/weather_split/` (weather subgroup tables and figures)
  - `results/env/pooled_significance/`
- `paper/`: dated result notes. The latest are `unified_results_2026-12-30.md` (unified study, 8 counties) and `other11_results_2026-12-30.md` (the other 11). `methods_draft.tex` is the draft Methods section for the paper. Earlier: `test_results_2026-10-27.md`, `importance_and_case_delay_2026-10-27.md`, `weather_split_2026-11-10.md` and `methods_comparison_2026-11-27.md`, which compares this pipeline with the dashboard pipeline and lists the decisions for unifying them.
- `scripts/env_export_dashboard.py` writes the frozen results in the dashboard's CSV format to `results/env/dashboard_export/`. `scripts/env_dashboard_update.py` builds a dashboard preview from the unified exports; with `--live` it updates the live dashboard (the CSVs in `results/media_env_walk_forward/`, the template's study section, `index.html`). Use `--live` only when Austin asks.

## Current findings (updated 2026-12-30)

**Unified study** (8 counties, test 2021–2024; details in `paper/unified_results_2026-12-30.md`):

- **RE beats E** at every horizon: −23 / −18 / −20% pooled error for XGBoost and −18 / −12 / −17% for the random forest at 1 / 3 / 6 months, all Holm-significant. It holds at case delays of 0, 1 and 3 months.
- **Media help only without case history.** EM beats E by 8–15% in the tree models (significant at 1 and 3 months for XGBoost, 3 and 6 for the random forest). REM is no better than RE for any model.
- **Best models:** XGBoost RE (median skill 0.23 / 0.13 / 0.18) and random forest RE/REM. Their edge over AR(12) and SARIMAX is not significant in the test period.
- **Precipitation** is the environmental group that matters most (+12% XGBoost RE error without it at h=6).
- **Ridge E/RE results are distorted by wildfire** values far above the training range. Don't read them as evidence about the environment.
- **Borderline stars:** the default 4,000 bootstrap draws are too few for 84 Holm-corrected tests. Use `--draws 100000`, with blocks 6 and 12, before calling a result significant.

**Unified study, other 11 counties** (test 2021–2024; details in `paper/other11_results_2026-12-30.md`):

- **RE beats E clearly at 1 month:** −17% for XGBoost and −13% for the random forest, in all 11 counties and in every noisy-county check.
- **The gain is smaller at 3 and 6 months** (−6 to −8% in the tree models, against −12 to −20% in the original 8). It is not significant at 3 months. At 6 months it is, but not without the three low-count counties (Solano, Sacramento, Santa Clara).
- **Media** again add nothing to RE. EM vs E is significant only for the random forest at 3 and 6 months.
- **Median skill:** XGBoost RE 0.21 / 0.09 / 0.06, random forest RE 0.15 / 0.14 / 0.08. Neither is significantly better than AR(12) or SARIMAX.
- Not run for these counties: ablation, permutation importance, case delays.

**October study** (`env_main_tuned`, data from 2001):

- Same main conclusions: RE beats E by about 20% for XGBoost, and XGBoost RE test skill is 0.22 / 0.14 / 0.19.
- **Environment helps mainly at 6 months.** Precipitation is the only group clearly important under both ablation and permutation importance.
- **Importance varies by county:** precipitation is strong in Fresno, San Diego, San Luis Obispo and Tulare, and near zero in Kern, Los Angeles and Orange. This is descriptive only; do not choose per-county features from test-period results.
- **Weather split (2026-11-10):** the LSTM's reliance on weather comes from wind (speed and run) and humidity; wind events and soil temperature are barely used. No single subgroup is needed (each changes error by less than about 5% when removed). The earlier gain from dropping all of weather for LSTM RE at h=6 appears only when all five are removed together, which suggests the LSTM overfits weather as a block. Main conclusions unchanged.
- Everything is predictive, not causal.

## Open follow-ups

- **Twitter gap:** `Media_per_county.csv` drops 12 months without news articles (2011-04 to 2017-01), along with their tweets; nine of those months had tweets (2–57). Our loader sets them to 0. The effect on results is not measured. Either run a sensitivity check or state it as a limitation.
- Paper: fill in the red TODO and CITE markers in `paper/methods_draft.tex`.
- **Zion's `notebooks/Media/Media_finalized.ipynb`** (on `main` since 2026-12-15) appears to apply the forecast horizon twice in `build_design_for_horizon`: features are shifted back by `h` and the target forward by `h`. Raise it with Zion before comparing those results with ours. The file is Zion's, so don't edit it.
- Dashboard: switched to the unified study on 2027-01-01 (19 counties, 7 feature sets, errors in cases per 100,000); see `DASHBOARD.md`. New CSVs need `git add -f`. `media_env_walk_forward.py combine` must not be run on the results folder.
- Unified study, to confirm with the team:
  - media lags 0–2 (mirrors the environmental features);
  - `mean_body_sentiment` grouped under news (the dashboard code lists it with Twitter).
- Paper: David/Mario will share an Overleaf template.
- Confirm the definition of `windeventcount` with the PI.
- Test a trend proxy and 24- and 36-month precipitation means to explain the pesticide effect (validation period only).
- Run the LSTM in the case-delay analysis.
- A one-county rerun, `results/env/env_main_tuned_56dede67` (Fresno, LR and XGBoost, seed 42), shares the frozen run's name. Its forecasts match the frozen run to 1e-15. The loaders now count each forecast once, so it no longer affects any table.
- Reproducibility note: on 2026-10-27 the frozen run's `predictions.csv` was rewritten during a period relabel. About 17% of values changed by roughly 1e-15, from CSV rounding. Regenerate from the frozen config if byte-exact files are needed.
