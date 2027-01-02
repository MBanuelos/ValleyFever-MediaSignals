# Unified Study Results: Other 11 Counties, Test 2021–2024

Written 2026-12-30. The run finished the same day.

- **Configuration.** `configs/env_unified_other11.json`, experiment ID `env_unified_other11_378549df`, frozen at commit `c4c5618` before the run. The freeze record is `results/env/studies/env_unified_other11/test_freeze.json`.
- **Data.** Contra Costa, Merced, Monterey, Riverside, Sacramento, San Bernardino, San Joaquin, Santa Barbara, Santa Clara, Solano and Stanislaus. The data period, delays, features and training window are the same as for the original 8 counties.
- **Tuning.** SARIMA orders were chosen for these counties on 2017–2020. The LSTM and random-forest settings were tuned on the original 8 counties and reused unchanged. XGBoost settings are fixed.
- **Runs.** 6 runs: the main run and the pesticide variant, each with seeds 42–44. There are no ablation, permutation-importance or case-delay runs for these counties.
- **Feature sets.** R = case history, E = environment, M = media. Combinations are RE, RM, EM and REM.
- **Checks.** No forecast is missing or negative, and every county, model, feature set and horizon has all 96 target months.

The 8-county results are in `unified_results_2026-12-30.md`. The two groups of counties were run and pooled separately.

## Summary

1. **Case history still improves on environment alone (RE vs E), clearly at 1 month.** Error falls by 17% for XGBoost and 13% for the random forest, in all 11 counties. This also holds when counties with data gaps or very few cases are left out.
2. **At 3 and 6 months the gain is smaller than in the original 8 counties:** 6–8% in the tree models, compared with 12–20%. At 3 months it is not significant. At 6 months it is, but not once the three counties with the fewest cases are left out.
3. **Media add nothing once case history is included,** as before. Without case history they lower error by 4–9% in the tree models, significant only for the random forest at 3 and 6 months.
4. **XGBoost RE is best at 1 month** (median skill 0.21). At 3 and 6 months all models have low skill, and XGBoost RE is not significantly better than "same month last year".
5. **XGBoost RE and random forest RE are not significantly better than AR(12) or SARIMAX** in the test period, as before.

## 1. Median skill vs seasonal naive

Skill = 1 − RMSE / RMSE(seasonal naive), median over 11 counties. The number of counties with positive skill is in parentheses.

| Model | h=1 test | h=3 test | h=6 test | h=1 val. | h=3 val. | h=6 val. |
|---|---|---|---|---|---|---|
| XGBoost RE | 0.21 (11) | 0.09 (8) | 0.06 (10) | 0.17 | 0.10 | 0.15 |
| XGBoost REM | 0.21 (11) | 0.09 (10) | 0.06 (7) | 0.18 | 0.16 | 0.13 |
| Random forest RE | 0.15 (11) | 0.14 (8) | 0.08 (10) | 0.20 | 0.15 | 0.15 |
| Random forest REM | 0.18 (11) | 0.11 (9) | 0.06 (8) | 0.22 | 0.17 | 0.17 |
| LSTM RE | 0.17 (10) | 0.07 (9) | 0.06 (7) | 0.24 | 0.18 | 0.12 |
| LSTM REM | 0.17 (9) | 0.04 (6) | −0.01 (5) | 0.24 | 0.16 | 0.15 |
| Ridge R = AR(12) | 0.11 (8) | 0.02 (6) | −0.01 (5) | 0.17 | 0.03 | −0.08 |
| Ridge RM | 0.12 (10) | 0.03 (7) | 0.01 (6) | 0.16 | 0.08 | 0.01 |
| Ridge RE | 0.14 (8) | 0.02 (7) | 0.11 (8) | 0.17 | 0.04 | 0.02 |
| Ridge REM | 0.16 (9) | 0.04 (7) | 0.07 (8) | 0.18 | 0.14 | 0.08 |
| SARIMA | 0.11 (9) | −0.02 (5) | −0.08 (4) | 0.22 | 0.15 | 0.10 |
| SARIMAX | 0.12 (11) | 0.03 (8) | −0.04 (3) | 0.23 | 0.16 | 0.09 |
| XGBoost EM | 0.11 (10) | 0.06 (10) | 0.00 (5) | 0.17 | 0.14 | 0.14 |
| Random forest EM | 0.09 (9) | 0.07 (9) | 0.04 (7) | 0.19 | 0.16 | 0.18 |
| LSTM EM | 0.15 (9) | 0.05 (7) | 0.01 (6) | 0.25 | 0.19 | 0.14 |
| Ridge EM | 0.05 (6) | −0.04 (5) | 0.00 (5) | 0.15 | 0.14 | 0.13 |
| XGBoost E | 0.04 (8) | 0.08 (6) | 0.04 (6) | 0.13 | 0.08 | 0.11 |
| Random forest E | 0.05 (7) | 0.03 (7) | 0.05 (8) | 0.15 | 0.13 | 0.13 |
| LSTM E | 0.14 (9) | 0.07 (6) | 0.03 (6) | 0.21 | 0.15 | 0.10 |
| Ridge E | −0.04 (5) | −0.05 (3) | −0.02 (4) | 0.08 | 0.11 | 0.01 |
| XGBoost M | 0.09 (9) | 0.04 (6) | 0.05 (6) | 0.16 | 0.14 | 0.13 |
| Random forest M | 0.06 (8) | 0.05 (9) | 0.07 (6) | 0.20 | 0.17 | 0.14 |
| LSTM M | 0.07 (8) | 0.04 (6) | 0.00 (5) | 0.23 | 0.15 | 0.12 |
| Ridge M | 0.02 (7) | −0.01 (5) | 0.00 (6) | 0.15 | 0.14 | 0.14 |
| XGBoost R | 0.07 (11) | −0.03 (5) | −0.05 (4) | 0.13 | 0.05 | −0.01 |
| Random forest R | 0.07 (11) | −0.01 (5) | −0.01 (5) | 0.20 | 0.13 | 0.09 |
| LSTM R | 0.18 (8) | 0.04 (6) | 0.00 (6) | 0.19 | 0.12 | 0.06 |
| XGBoost RM | 0.14 (11) | 0.01 (7) | 0.00 (5) | 0.20 | 0.15 | 0.12 |
| Random forest RM | 0.12 (11) | 0.03 (8) | 0.02 (6) | 0.23 | 0.18 | 0.13 |
| LSTM RM | 0.13 (9) | 0.09 (7) | 0.02 (6) | 0.23 | 0.15 | 0.08 |
| Climatology | −0.03 (3) | −0.03 (3) | −0.03 (3) | 0.06 | 0.06 | 0.06 |

- XGBoost RE, XGBoost REM, random forest RE and random forest REM have positive skill in all 11 counties at 1 month.
- Case history alone is weaker here than in the original 8 counties: AR(12) has a median 1-month test skill of 0.11, compared with 0.24.
- Test skill is mostly lower than validation skill, most clearly at 3 and 6 months.

## 2. Contrasts, test period

Pooled change in RMSE (geometric mean over counties); negative means the first option is better. Brackets give the 95% block-bootstrap interval, followed by the number of counties where the first option is better.

✱ = Holm-adjusted p < 0.05 with 100,000 bootstrap draws at both block lengths (6 and 12 months). The correction covers all 84 comparisons within a period.

| Contrast | h=1 | h=3 | h=6 | Validation (h=1 / 3 / 6) |
|---|---|---|---|---|
| XGBoost: RE vs E | −17% [−25, −9] 11/11 ✱ | −8% [−15, −3] 10/11 | −8% [−11, −4] 7/11 ✱ | −6 / −5 / −3 % |
| Random forest: RE vs E | −13% [−21, −6] 11/11 ✱ | −8% [−14, −3] 8/11 | −6% [−9, −4] 7/11 ✱ | −10 / −7 / −4 % |
| LSTM: RE vs E | −4% [−7, −1] 8/11 | −2% [−5, +1] 8/11 | −2% [−5, 0] 6/11 | −2 / −1 / −1 % |
| Ridge: RE vs E | −15% [−21, −9] 11/11 ✱ | −13% [−20, −7] 11/11 ✱ | −11% [−18, −6] 7/11 ✱ | −12 / +2 / +2 % |
| XGBoost: RE vs R | −10% [−16, −1] 9/11 | −7% [−13, 0] 9/11 | −6% [−11, −1] 7/11 | −5 / −6 / −9 % |
| Random forest: RE vs R | −3% [−6, +3] 8/11 | −4% [−6, +2] 8/11 | −4% [−8, +1] 7/11 | −1 / −3 / −6 % |
| LSTM: RE vs R | −3% [−5, +4] 8/11 | −3% [−6, 0] 6/11 | −3% [−8, +2] 6/11 | −5 / −5 / −6 % |
| Ridge: RE vs R | −1% [−8, +9] 5/11 | −2% [−5, +5] 8/11 | −6% [−10, 0] 8/11 | −1 / −7 / −9 % |
| XGBoost: REM vs RE | +1% [−4, +4] 4/11 | 0% [−4, +3] 6/11 | +3% [−2, +6] 4/11 | −2 / −5 / −6 % |
| Random forest: REM vs RE | −1% [−4, +1] 6/11 | −1% [−3, +1] 6/11 | +1% [−1, +2] 4/11 | −2 / −3 / −2 % |
| LSTM: REM vs RE | +2% [−2, +5] 3/11 | +3% [+1, +7] 4/11 | +3% [+1, +7] 4/11 | −1 / −1 / −4 % |
| XGBoost: EM vs E | −9% [−18, −1] 9/11 | −7% [−13, −2] 8/11 | −4% [−9, 0] 6/11 | −5 / −8 / −8 % |
| Random forest: EM vs E | −9% [−16, −3] 9/11 | −8% [−13, −4] 10/11 ✱ | −4% [−8, −2] 6/11 ✱ | −6 / −6 / −4 % |
| LSTM: EM vs E | −1% [−5, +4] 6/11 | 0% [−4, +7] 5/11 | +3% [−1, +6] 4/11 | −5 / −4 / −5 % |
| XGBoost: RM vs R | −5% [−11, 0] 8/11 | −2% [−6, +3] 6/11 | 0% [−8, +5] 5/11 | −7 / −10 / −10 % |
| Random forest: RM vs R | −2% [−5, +1] 7/11 | −3% [−6, +1] 8/11 | −1% [−4, +1] 7/11 | −3 / −6 / −5 % |
| LSTM: RM vs R | +1% [−1, +7] 6/11 | −2% [−3, +3] 7/11 | 0% [−2, +2] 7/11 | −5 / −4 / −6 % |
| XGBoost: M vs E | −6% [−20, +6] 7/11 | −4% [−14, +5] 7/11 | −2% [−11, +4] 5/11 | −2 / −8 / −4 % |
| Random forest: M vs E | −7% [−18, +1] 9/11 | −6% [−15, 0] 7/11 | −1% [−10, +4] 4/11 | −5 / −7 / −3 % |
| LSTM: M vs E | +2% [−4, +8] 6/11 | +2% [−2, +8] 5/11 | 0% [−4, +6] 5/11 | −3 / −1 / −2 % |
| XGBoost RE vs AR(12) | −10% [−16, +9] 9/11 | −6% [−13, +11] 8/11 | −6% [−11, +6] 9/11 | −2 / −12 / −19 % |
| XGBoost RE vs SARIMAX | −6% [−11, +9] 8/11 | −7% [−12, +6] 9/11 | −10% [−16, +6] 10/11 | +5 / +5 / −3 % |
| Random forest RE vs AR(12) | −6% [−10, +4] 8/11 | −6% [−10, +4] 10/11 | −8% [−12, 0] 10/11 | −6 / −16✱ / −23✱ % |
| Random forest RE vs SARIMAX | −1% [−4, +5] 7/11 | −7% [−9, −1] 7/11 | −11% [−15, 0] 10/11 | +1 / −1 / −8 % |
| XGBoost RE vs seasonal naive | −19% [−26, −10] 11/11 ✱ | −9% [−20, +4] 8/11 | −7% [−17, +6] 10/11 | −17 / −9 / −9 % |
| SARIMAX vs SARIMA | −2% [−5, +4] 8/11 | −2% [−5, +8] 8/11 | −1% [−4, +4] 5/11 | 0 / −3 / 0 % |
| LSTM E vs seasonal naive | −13% [−21, −5] 9/11 | −7% [−18, +2] 6/11 | −4% [−14, +7] 6/11 | −21✱ / −14 / −10 % |
| LSTM E vs Ridge E | −16% [−24, −9] 10/11 ✱ | −14% [−22, −9] 9/11 ✱ | −9% [−14, −4] 9/11 ✱ | −17 / −9 / −10 % |

- **RE vs E** favors RE for every model at every test horizon, but it is small and not significant for the LSTM.
- **RE vs E was smaller in validation** (3–6% for XGBoost, 4–10% for the random forest) and not significant there. The 1-month test result is therefore stronger than validation suggested.
- **RE vs R** favors RE by 6–10% for XGBoost and 3–4% for the random forest. None of these is significant after correction.

**RE vs E, compared with the original 8 counties (test)**

| Model | Counties | h=1 | h=3 | h=6 |
|---|---|---|---|---|
| XGBoost | Original 8 | −23% ✱ | −18% ✱ | −20% ✱ |
| XGBoost | Other 11 | −17% ✱ | −8% | −8% ✱ |
| Random forest | Original 8 | −18% ✱ | −12% ✱ | −17% ✱ |
| Random forest | Other 11 | −13% ✱ | −8% | −6% ✱ |

The difference between the two groups was not itself tested.

## 3. Do the noisy counties drive the result?

The groups below were fixed before this run had produced any forecasts (`scripts/env_county_sensitivity.py`). The Holm correction is applied within each group of counties.

- **Data gaps in the test period:** Merced has no weather or precipitation data from May 2024 (soil temperature from April 2024). Santa Clara has no PM10 for 2023–2024, and Contra Costa none for 2024. Solano also lacks PM10 for January–July 2020, in the validation period.
- **Few cases:** Solano, Sacramento and Santa Clara had roughly 5 or fewer cases a month in 2017–2020. Solano reported a rate of zero in 47 of 168 months.

| Contrast | Counties | h=1 | h=3 | h=6 |
|---|---|---|---|---|
| XGBoost: RE vs E | All 11 | −17% [−25, −9] 11/11 ✱ | −8% [−15, −3] 10/11 | −8% [−11, −4] 7/11 ✱ |
| XGBoost: RE vs E | Without Merced, Santa Clara, Contra Costa | −19% [−28, −11] 8/8 ✱ | −9% [−15, −3] 7/8 | −9% [−13, −4] 6/8 ✱ |
| XGBoost: RE vs E | Without Solano, Sacramento, Santa Clara | −19% [−29, −11] 8/8 ✱ | −6% [−15, 0] 7/8 | −6% [−12, 0] 4/8 |
| XGBoost: RE vs E | Without any of those five | −22% [−32, −13] 6/6 ✱ | −7% [−15, −1] 5/6 | −9% [−16, −3] 4/6 |
| Random forest: RE vs E | All 11 | −13% [−21, −6] 11/11 ✱ | −8% [−14, −3] 8/11 | −6% [−9, −4] 7/11 ✱ |
| Random forest: RE vs E | Without Merced, Santa Clara, Contra Costa | −15% [−24, −7] 8/8 ✱ | −9% [−16, −4] 6/8 ✱ | −8% [−12, −5] 6/8 ✱ |
| Random forest: RE vs E | Without Solano, Sacramento, Santa Clara | −13% [−24, −6] 8/8 ✱ | −6% [−15, 0] 5/8 | −4% [−9, −1] 4/8 |
| Random forest: RE vs E | Without any of those five | −16% [−27, −7] 6/6 ✱ | −8% [−17, −2] 4/6 | −7% [−13, −3] 4/6 ✱ |
| Random forest: EM vs E | All 11 | −9% [−16, −3] 9/11 | −8% [−13, −4] 10/11 ✱ | −4% [−8, −2] 6/11 ✱ |
| Random forest: EM vs E | Without Merced, Santa Clara, Contra Costa | −11% [−18, −4] 7/8 | −9% [−15, −5] 7/8 ✱ | −5% [−9, −2] 4/8 |
| Random forest: EM vs E | Without Solano, Sacramento, Santa Clara | −6% [−15, −1] 6/8 | −5% [−11, −1] 7/8 | 0% [−5, +2] 3/8 |
| Random forest: EM vs E | Without any of those five | −8% [−17, −2] 5/6 | −6% [−14, −2] 5/6 | −2% [−7, +2] 2/6 |

- **1 month:** RE vs E is significant for both tree models in every group of counties.
- **6 months:** RE vs E loses significance for both models without the low-count counties. Without all five counties it is significant only for the random forest.
- **Media:** the random forest's 6-month EM gain is not significant in any reduced group. Its 3-month gain survives only when the data-gap counties are left out.
- Leaving out counties also leaves less data, so a lost star does not show that the effect is absent.

## 4. By county

Test skill vs seasonal naive. The rate is the mean monthly rate per 100,000 in 2021–2024.

| County | Mean test rate | XGBoost RE (h=1 / 3 / 6) | Random forest RE (h=1 / 3 / 6) | XGBoost E (h=1 / 3 / 6) |
|---|---|---|---|---|
| Contra Costa | 0.96 | 0.14 / 0.09 / 0.01 | 0.09 / 0.05 / 0.02 | 0.04 / 0.09 / 0.05 |
| Merced | 3.27 | 0.29 / 0.17 / 0.18 | 0.22 / 0.16 / 0.15 | 0.18 / 0.12 / 0.21 |
| Monterey | 3.46 | 0.26 / 0.00 / 0.00 | 0.03 / −0.04 / 0.03 | 0.02 / −0.02 / −0.01 |
| Riverside | 1.44 | 0.21 / 0.08 / 0.09 | 0.21 / 0.14 / 0.11 | −0.21 / −0.25 / −0.32 |
| Sacramento | 0.40 | 0.16 / 0.18 / 0.19 | 0.22 / 0.23 / 0.23 | −0.03 / −0.04 / 0.07 |
| San Bernardino | 0.75 | 0.08 / −0.10 / −0.04 | 0.02 / −0.07 / −0.03 | −0.29 / −0.22 / −0.18 |
| San Joaquin | 2.95 | 0.22 / 0.04 / 0.06 | 0.15 / 0.02 / 0.03 | 0.09 / 0.08 / 0.07 |
| Santa Barbara | 1.68 | 0.29 / 0.22 / 0.17 | 0.24 / 0.15 / 0.08 | 0.18 / 0.17 / 0.07 |
| Santa Clara | 0.40 | 0.24 / 0.21 / 0.10 | 0.24 / 0.19 / 0.14 | 0.17 / 0.09 / −0.13 |
| Solano | 0.60 | 0.04 / 0.10 / 0.01 | 0.13 / 0.14 / 0.11 | 0.01 / 0.08 / −0.02 |
| Stanislaus | 1.93 | 0.16 / −0.04 / 0.01 | 0.09 / 0.00 / 0.02 | 0.06 / −0.05 / 0.04 |

- **Riverside and San Bernardino** do much worse than "same month last year" with environment alone (XGBoost E skill −0.18 to −0.32). Adding case history brings Riverside to positive skill at every horizon, and San Bernardino at 1 month only.
- **Merced, Sacramento, Santa Barbara and Santa Clara** have the best 6-month skill for XGBoost RE (0.10–0.19). In Monterey, San Bernardino, Solano, Contra Costa and Stanislaus it is about zero.
- This is descriptive. Do not choose per-county models or features from it.

## 5. Pesticide, if it were available on time

The variant adds fungicide and rodenticide use at the forecast month. Real data arrive 24–35 months late, so this is not a usable forecast.

- **RE models, test:** error changes by about 2% or less for every model and horizon.
- **E models, test:** XGBoost improves by 6% at 1 month and 4% at 3 months. All other changes are within about 2%.
- **Validation:** XGBoost E changes by about 1% or less, so its test-period gain is not consistent. The largest change for any model is +3% (Ridge RE at 1 month).
- These changes are descriptive; no significance test was run on them.

## 6. Caveats

- **New counties, same years.** These counties' test outcomes were not used in any earlier analysis here, but the study design and the 8-county test results were already known. Statewide events in 2021–2024 affect both groups.
- **Settings tuned elsewhere.** The LSTM and random forest might do better with settings tuned on these counties. We did not try this.
- **Low rates.** Mean test rates are 0.4–3.5 per 100,000, so a few cases can change a month's rate noticeably.
- **Filling data gaps.** Gaps are filled with the last value for up to 3 months. After that, XGBoost handles missing inputs itself, the random forest and Ridge use the training median, and the LSTM and SARIMAX use the training mean.
- **Ridge and wildfire.** In the original 8 counties, extreme wildfire values distorted Ridge E and RE. This was not checked here, so read those rows with care.
- **Media.** Every county gets the same series, selected by search term and not by location. Twitter values are missing from the merged file, and set to zero in our inputs, in nine months between 2011 and January 2017.
- Everything here is predictive, not causal.

## 7. Files and commands

All outputs are in `results/env/studies/env_unified_other11/`, which git ignores:

- `main_comparison_env_unified_other11_test/` and `..._validation/`: skill and contrast tables
- `pooled_significance/county_sensitivity/county_sensitivity.csv`: all contrasts with 100,000 draws, both block lengths, all county groups (the source of every ✱ here)
- `pooled_significance/pooled_contrasts_env_unified_other11_block6.csv`: the standard table with 4,000 draws
- `figures/`, `tuning/`

```
python scripts/env_run_all.py --config configs/env_unified_other11.json --test --stages main variants --n-jobs 11
python scripts/env_county_sensitivity.py . --name env_unified_other11 --draws 100000
```
