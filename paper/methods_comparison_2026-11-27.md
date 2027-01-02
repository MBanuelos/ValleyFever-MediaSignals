# Comparing the Two Forecasting Pipelines (2026-11-27)

For the team meeting on unifying the models. The project has two forecasting pipelines:

- **Environmental study (Austin):** `src/env_forecast/`, configs in `configs/`, results in `results/env/`. Frozen configuration `env_main_tuned`.
- **Dashboard pipeline (Jules, Zion):** `src/media_env_walk_forward.py`, results in `results/media_env_walk_forward/`, shown in `dashboard.html`.

Both use a rolling 120-month training window, forecast 1, 3 and 6 months ahead with direct models, and are scored on 2021–2024. Beyond that they differ in ways that make their numbers impossible to compare directly. The methodology section needs one design, so the team has to settle the points in section 3.

This note describes both pipelines as they are in the repository. It does not change either one.

## 1. Side by side

| | Environmental study | Dashboard pipeline |
|---|---|---|
| Target | `rate_per_100k`, monthly rate per 100,000 | Month-to-month change in log(1 + rate) |
| Error scale | Rate (RMSE, MAE); skill vs seasonal naive | Log-change scale; rate-scale errors also saved |
| What "h months ahead" means | Error of the forecast for month t+h only | Errors averaged over months t+1 … t+h |
| Case-data delay | 1 month (sensitivity runs at 0 and 3) | 0 (the case value at the forecast month is used) |
| Environmental data delay | 1 month; wildfire 2 months | 0 (the value at the forecast month is used) |
| Pesticide data | Excluded: released 24–35 months late (`paper/pesticide_test_2026-10-26.md`) | Included, as if available at the forecast month |
| Feature sets | R = case history; E = environment only, **no case history**; RE = both | `env_only`, `media_only`, `media_env`, each **with** case history; `ar_only` saved as a diagnostic |
| Environmental features | Lags 0–2 of each variable; 6- and 12-month precipitation means | Each variable at one lag (the forecast month) |
| Case-history features | Rate lags 0–11 (AR(12)), same month last year, calendar terms | Log changes at lags 0–2, same month last year |
| Counties | 8 (Fresno, Kern, Los Angeles, Orange, San Diego, San Luis Obispo, Tulare, Ventura) | Top 10 by cases (the 8 plus Riverside and San Joaquin), plus 9 other counties; San Mateo and Alameda excluded by request |
| Evaluation period | Validation 2017–2020, test 2021–2024 | Forecasts 2021-02 to 2024-12 |
| Tuning | On the validation period only, then frozen before one test run | Grid search once, on the first training window, with time-series CV |
| Models | Seasonal naive, climatology, AR(12) (ridge on case history), SARIMA, SARIMAX, XGBoost, LSTM | Seasonal naive, no change, ridge, random forest, XGBoost, SARIMAX, LSTM |
| XGBoost | 300 trees, learning rate 0.05, depth 2, fixed | 100 trees; depth 2–3 and learning rate 0.05–0.1 chosen by grid |
| LSTM | PyTorch, 24-month lookback, 32 hidden units, dropout 0.3, early stopping; settings chosen on validation | NumPy (`src/numpy_lstm.py`), 6-month lookback, 24 hidden units, 60 epochs |
| SARIMAX | County orders chosen by AIC on validation windows; 5 fixed regressors, each lagged by horizon + delay | AIC grid on the first window; the 5 regressors most correlated with the target; regressors lagged 6 months |
| Seeds | 42, 43, 44 (seed-dependent models averaged) | 5 |
| Significance | Pooled geometric-mean RMSE ratio, block bootstrap, Holm correction; Diebold–Mariano per county | Percent improvement over baselines |

The names don't line up. The dashboard's `env_only` corresponds to the environmental study's **RE**, not to E. Nothing in the dashboard corresponds to E, which forecasts without any case history.

### Why the environmental study made each choice

The third column gives the cost of each choice, or where the dashboard's choice has a point. Sources are the dated notes in `paper/`.

| Choice | Why the environmental study chose it | Cost, or where the dashboard's choice has a point |
|---|---|---|
| Target: the rate | It is the quantity public health reads and the paper reports. It also needs no starting value, so a model without case history (E) can still predict it. | Rates are skewed: Kern averages 20 cases per 100,000, the other counties 0.4–5.6. Skill scores and the pooled geometric mean deal with that. The log change is more stable over time and comparable across counties, which suits tree models. |
| Errors on the rate scale, skill vs seasonal naive | Errors in cases per 100,000 are easy to interpret. Skill is scale-free, so counties can be compared and pooled. | Log-change errors measure relative error directly, but they are hard to explain and depend on the baseline used. |
| "h months ahead" = month t+h only | It is the standard definition of an h-step forecast, and it answers "how well can we forecast 6 months out". | Averaging months 1–h answers a different, valid question (how good the whole 6-month path is). It mixes easy short-range months into the 6-month score. |
| Case delay of 1 month | CDPH publishes preliminary monthly counts within about a month (`data_availability_and_case_lag_2026-10-26.md`). Delays of 0 and 3 months were run as sensitivity checks, and the main results hold. | Our series is the final, revised count, so even a 1-month delay is optimistic: real-time counts for recent months are incomplete. A delay of 0 assumes the count for the current month is already known. |
| Environmental delays of 1–2 months | Weather (CIMIS) and air quality (AirNow) are available within days. A 1-month delay means only completed months are used. Wildfire acreage gets 2 months because its source and update timing are uncertain. | A delay of 0 is only slightly optimistic for weather and air quality, but it uses each month's value before that month is over. |
| Pesticide excluded | CDPR releases pesticide-use data 17–21+ months after the end of each year. At its real delay it did not improve RE (`pesticide_test_2026-10-26.md`). | Including it at the forecast month uses data that would not exist for about two years, so the forecast could not be made in practice. |
| E has no case history | The PI asked whether Valley Fever can be forecast when case data are late or missing. Only a model without case history answers that. | None for the question. The dashboard's sets always include case history, so they cannot answer it. |
| Environmental lags 0–2, precipitation means over 6 and 12 months | The working hypothesis is that rain grows the fungus and later dry, windy months spread spores, so earlier precipitation should matter. The lags let the models pick the timing. Precipitation turned out to be the most important group. | More features on about 120 training rows. Shallow trees and regularised models limit overfitting. |
| Case history: 12 monthly lags | One year of history covers the seasonal cycle, and with ridge it is the AR(12) baseline the PI asked for. | Three lags (dashboard) are fewer inputs, but they cannot capture the annual pattern except through the same-month-last-year term. |
| 8 counties | The 8 counties were chosen at the start of the project. The notes don't record the reason. | The dashboard's top 10 adds Riverside and San Joaquin. Both have complete data, so adding them is a simple extension. |
| Validation 2017–2020, test 2021–2024 scored once | A standard holdout: every tuning and feature decision uses 2017–2020, so the 2021–2024 numbers are an honest estimate of future performance. | Tuning inside the first window (dashboard) is also leak-free. However, the dashboard picks each county's "best model" by its 2021–2024 error, which is model selection on the evaluation period and makes the best scores optimistic. |
| SARIMA orders and LSTM settings chosen on validation | Settings are judged on forecasts of months the model has not seen, the same way they are used. | A grid inside the first window (dashboard) uses only older data and is never revisited for later years. |
| XGBoost: 300 shallow trees, fixed | Depth-2 trees, a low learning rate and subsampling are conservative choices for about 120 training rows. Validation results supported them. | They were not grid-searched, so other settings might do slightly better. |
| LSTM: 24-month lookback, early stopping | Two full seasonal cycles of input. Early stopping on a held-out part of each training window limits overfitting. Settings came from a validation grid. | Training takes longer. The dashboard's 60 fixed epochs without early stopping may under- or over-train. |
| SARIMAX: 5 regressors chosen in advance, lagged by horizon + delay | The regressors are fixed from the hypothesis rather than selected from the data. The lag ensures no future environmental value is used. | The dashboard picks the 5 regressors most correlated with the target, which is data-driven, and its fixed 6-month lag also avoids using future values for horizons up to 6. |
| Seeds 42, 43, 44 | Averaging three seeds separates real model differences from training randomness. In validation, the untuned LSTM's skill at 3 months ranged from −0.12 to −0.02 across seeds alone (`model_comparison_val_2026-10-26.md`). | Three times the run time for XGBoost and the LSTM. |
| Pooled geometric mean, block bootstrap, Holm | The geometric mean keeps Kern from dominating. The block bootstrap respects month-to-month correlation in the errors. Holm corrects for testing many contrasts. With 8 counties, per-county tests alone have little power. | More complex to explain than a percent improvement. |

## 2. Why "SARIMAX beats the LSTM" and "XGBoost is best" are both true

The two findings don't contradict each other. Both pipelines find the LSTM weaker than SARIMAX:

- **Environmental study, test period.** Median skill vs seasonal naive at 1 / 3 / 6 months: SARIMAX 0.21 / 0.13 / 0.01, LSTM RE 0.19 / 0.10 / 0.02, XGBoost RE 0.22 / 0.14 / 0.19. SARIMAX is ahead of the LSTM at 1 and 3 months. XGBoost RE's lead is mainly at 6 months, and its edge over SARIMAX and AR(12) is not significant in the test period.
- **Dashboard, environment set, top 10 counties.** Median improvement over the dashboard's seasonal naive at 1 / 3 / 6 months: random forest 31 / 30 / 28%, ridge 30 / 29 / 27%, XGBoost 29 / 25 / 25%, SARIMAX 29 / 28 / 25%, LSTM 14 / 12 / 8%. On the dashboard's log-change scale, SARIMAX, random forest or ridge has the lowest error in every county at every horizon.

Three design choices explain most of the remaining gap:

1. **Horizon definition.** The dashboard's 6-month score averages months 1 to 6, so most of it comes from short horizons, where SARIMAX and simple models are strong. The environmental study's 6-month score is month t+6 alone, where XGBoost RE does best.
2. **Different baselines.** The dashboard's seasonal naive repeats last year's *change*. The environmental study's repeats last year's *rate*. Percent improvements over them are not comparable.
3. **Tuning.** The dashboard's XGBoost has 100 trees and chooses its settings on the first window. The environmental study's was set on 2017–2020.

## 3. Decisions for the team

Each decision lists the options, a recommendation, and what changes in each pipeline. The recommendations are Austin's and are open for discussion.

### D1. What the models predict, and on what scale errors are reported

- **Options:** the rate; log(1 + rate); the month-to-month change in log(1 + rate).
- **Constraint:** a change target needs the last observed case rate as its starting point. An environment-only model (E) has no case history by definition, so it cannot predict a change. Choosing the change target rules out the E vs RE comparison, which is the PI's key contrast.
- **Recommendation:** each model may train on whatever scale suits it (the environmental study already lets each model train on log(1 + rate) if set). Report every error on the rate scale, with skill vs seasonal naive defined on the rate.
- **Change needed:** none in the environmental study. The dashboard pipeline already saves rate-scale errors, so it would mainly need to report those and add an E set.

### D2. What "h months ahead" means

- **Options:** the forecast for month t+h only; or the average error over months t+1 … t+h.
- **Recommendation:** month t+h only. It is the usual definition, and it is what "6 months ahead" means to a reader.
- **Change needed:** none in the environmental study. The dashboard pipeline already fits a separate model for every step 1–6, so it only needs to score step h instead of averaging.

### D3. When data become available

- **Options:** everything available at the forecast month (dashboard); or realistic publication delays (environmental study: cases 1 month, weather and air quality 1 month, wildfire 2 months).
- **Recommendation:** realistic delays. The paper's point is forecasting before data arrive, and the environmental study shows the case delay matters: with a 3-month case delay, case-only models lose most of their 1-month skill (`paper/importance_and_case_delay_2026-10-27.md`).
- **Open question:** how quickly news and Twitter data are available. If media data arrive within the month, their delay is 0.

### D4. Pesticide data

- **Recommendation:** leave them out of the main models, or include them only at their real 24–35 month delay. At that delay they did not improve RE (`paper/pesticide_test_2026-10-26.md`).

### D5. Feature sets and their names

- **Proposal:** R (case history), E (environment only), RE (case history + environment), plus media sets on the same pattern, for example RM (case history + media) and REM (all three). A media-only set without case history (M) would mirror E.
- **Mapping from the dashboard:** `env_only` → RE, `media_only` → RM, `media_env` → REM, `ar_only` → R.

### D6. Validation and test periods, and how tuning is done

- **Recommendation:** validation 2017–2020 for every tuning and feature decision, test 2021–2024 scored once after freezing.
- **Constraint:** media data start in 2011-01. With a 120-month window, the first media forecast is 2021-02, so media models cannot have a 2017–2020 validation period with a full window. Options:
  - a shorter window for every model (for example 72 months, which allows validation from 2017);
  - keep the 120-month window and tune media models by time-series cross-validation inside the first window, as the dashboard does now;
  - accept different tuning procedures for environmental and media models, and say so in the methods.

### D7. Counties

- **Recommendation:** the top 10 counties for the paper (the current 8 plus Riverside and San Joaquin), with the other counties in the dashboard or an appendix.
- **Note:** both new counties have complete environmental data from 2001, so the environmental study can add them with a config change. SARIMA orders for the two new counties would be chosen on the validation period first.

### D8. Models and settings

- **PI's model set:** AR and SARIMAX as baselines; XGBoost and LSTM as test models; seasonal naive and climatology as references. Ridge and random forest could stay in the dashboard as extras.
- **Recommendation:** one implementation of each model, shared by both strands, rather than two versions with different settings. The simplest route is to add media data to the environmental harness as one more variable group with its own delay. The harness already handles delays, seeds, the validation/test split and provenance. This takes about half a day of coding, plus run time.
- **Seeds:** 42, 43, 44 for every seed-dependent model.

### D9. Metrics and statistics

- **Recommendation:** RMSE and MAE on the rate scale, skill vs seasonal naive, pooled change across counties (geometric mean of RMSE ratios) with a block-bootstrap interval and Holm correction, and Diebold–Mariano tests per county.

## 4. Caution about the test period

The 2021–2024 results of both pipelines have already been seen. Harmonising the protocol is fine if each choice is made on principle (what data are really available, what "6 months ahead" means), not because it gives better 2021–2024 numbers. Any choice that involves tuning (window length, model settings, features) should be made on 2017–2020 only. The paper should state which choices were made after the first test run.

## 5. Rerunning the environmental study after the decisions

Everything on the environmental side can be rerun with one command. Each decision corresponds to a field in a new config that extends the frozen one:

| Decision | Config field |
|---|---|
| D3 delays | `rate.availability_lag` (cases); `env_families.<group>.availability_lag` |
| D4 pesticide | add or remove the `ag_chemicals` group (defined in `configs/env_baseline.json`) |
| D6 periods, window | `eval_start`, `test_start`, `eval_end`, `window_months` |
| D7 counties | `counties` |
| D8 models, settings | `models`, `model_params` |
| D1 model scale | `model_params.<model>.log_target` |
| Seeds | `--seeds` option of the rerun script |

A change target (D1) and averaged horizons (D2) are not supported, and would need code changes if the team chooses them. Media features, the random forest, an expanding window and a training start date were added on 2026-11-29 (section 6).

Steps for a new configuration, for example the top 10 counties:

1. Create `configs/env_<name>.json` with `"extends": "env_main_tuned.json"`, a new `"name"`, and the changed fields.
2. If new counties are added, choose their SARIMA orders on the validation period:
   `python scripts/env_tune_val.py sarima-orders --config configs/env_<name>.json --out results/env/studies/env_<name>/tuning`, then copy the orders into the config.
3. Check the plan: `python scripts/env_run_all.py --config configs/env_<name>.json --validation-only --dry-run`.
4. Run the validation period and all analyses: `python scripts/env_run_all.py --config configs/env_<name>.json --validation-only --n-jobs 8`. Results go to `results/env/studies/env_<name>_val/`.
5. Once the team agrees the configuration is final, commit it and score the test period once: `python scripts/env_run_all.py --config configs/env_<name>.json --test --n-jobs 8`. This first writes a freeze record, and refuses to run if the config changes afterwards.

For 8 counties the full study is 39 runs: the main runs, case delays 0 and 3, 8 ablations and 2 importance runs, each with 3 seeds. From the October run times (about 12 minutes per ablation run and 14 per importance run with `--n-jobs 8`), that is about 8 hours on the laptop. The validation-only pass forecasts half as many months, so it takes about half as long, and 10 counties take about a quarter longer. Runs already done are skipped, so a stopped run can be restarted with the same command.

## 6. Agreed configuration (2026-11-29)

The team chose the following. It is implemented as `configs/env_unified.json`; run names start with `env_unified`.

| Decision | Choice |
|---|---|
| D1 target, errors | `rate_per_100k`; RMSE and MAE on the rate scale; skill vs seasonal naive |
| D2 horizon | Month t+h only |
| D3 delays | Cases 1 month (sensitivity 0 and 3); environment 1 month, wildfire 2 months; media 0 (used at the forecast month) |
| D4 pesticide | Excluded from the main runs; a variant includes it at the forecast month as a "what if timely" check (`configs/variants/pesticide_at_forecast_month.json`) |
| D5 feature sets | R, E, RE (Austin); EM, REM (Jules); M, RM (Zion) |
| D6 data, window, periods | Data from 2011-01 for every model, so the comparison with media is fair. Training starts 2012-01 (the first month with complete inputs); expanding window. Validation 2017–2020, test 2021–2024 scored once after freezing |
| D7 counties | The original 8 first; the other 11 after, if useful; never San Mateo or Alameda |
| D8 models | Seasonal naive, climatology, Ridge (`lr`, ridge with in-window CV; with R it is AR(12)), SARIMA, SARIMAX, random forest, XGBoost (300 trees, learning rate 0.05, depth 2), LSTM; one shared implementation in `src/env_forecast/`; seeds 42–44 |
| D9 statistics | Pooled change with block bootstrap and Holm for headline claims; skill vs seasonal naive in tables; Diebold–Mariano per county as support |

Why the window changed:
- With data from 2011 and 12 monthly rate lags, the first training row with complete inputs is January 2012.
- The first 6-month validation forecast (January 2017, made in July 2016) can then use only 48 months of training rows.
- So a 120-month window is impossible.
- A rolling 48-month window would throw away data later on.
- The expanding window uses everything available at each forecast: 48 rows at first, about 143 by 2024.

Consequences:
- **This is a new study.** SARIMA orders, LSTM settings and random-forest settings must be chosen again on 2017–2020 before the single test run.
- **Media data:**
  - The signal is one shared series, selected by search term and not limited to California. Every county gets the same values; media can only explain changes over time.
  - 12 months between 2011 and 2017 have no media records. Counts are set to 0 for those months and the other columns carry their last value forward.
- **Small samples:** REM has 70 inputs against 48 training rows at the first validation forecast, so regularised and tree models are favoured over plain regression.
