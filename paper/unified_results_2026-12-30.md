# Unified Study Results: 8 Counties, Test 2021–2024

Written 2026-12-30. The test run finished on 2026-11-30.

- **Configuration.** `configs/env_unified.json`, experiment ID `env_unified_d3adba67`, frozen at commit `6367ffe` before the test run. The freeze record is `results/env/studies/env_unified/test_freeze.json`.
- **Data.** Fresno, Kern, Los Angeles, Orange, San Diego, San Luis Obispo, Tulare and Ventura. All models use data from 2011-01, with an expanding training window that starts in 2012-01.
- **Tuning.** SARIMA orders, LSTM settings and random-forest settings were chosen on 2017–2020 only. The test period (2021–2024) was scored once and nothing was changed afterwards.
- **Runs.** 42 runs: main runs, case delays of 0 and 3 months, ablations, permutation importance, and the pesticide variant. Random forest, XGBoost and the LSTM are averaged over seeds 42–44.
- **Feature sets.** R = case history, E = environment, M = media. Combinations are RE, RM, EM and REM.

## Summary

1. **Case history improves on environment alone (RE vs E).** It lowers error by 18–23% for XGBoost and 12–18% for the random forest, significant at every horizon. This is the key contrast, and it matches the October study.
2. **Media help when case history is missing, and add nothing once it is included.** EM beats E by 8–15% in the tree models. REM and RE differ by 4% or less in the tree models.
3. **XGBoost RE and random forest RE/REM have the most consistent skill across horizons.** They are not significantly better than AR(12) or SARIMAX in the test period.
4. **Precipitation is the environmental group that matters most,** mainly at 6 months.

## 1. Median skill vs seasonal naive

Skill = 1 − RMSE / RMSE(seasonal naive), median over 8 counties. The number of counties with positive skill is in parentheses.

| Model | h=1 test | h=3 test | h=6 test | h=1 val. | h=3 val. | h=6 val. |
|---|---|---|---|---|---|---|
| XGBoost RE | 0.23 (8) | 0.13 (7) | 0.18 (8) | 0.25 | 0.15 | 0.09 |
| XGBoost REM | 0.22 (8) | 0.14 (8) | 0.13 (7) | 0.24 | 0.16 | 0.11 |
| Random forest RE | 0.21 (8) | 0.14 (8) | 0.17 (8) | 0.22 | 0.12 | 0.13 |
| Random forest REM | 0.21 (8) | 0.13 (8) | 0.18 (8) | 0.23 | 0.12 | 0.15 |
| LSTM RE | 0.19 (8) | 0.11 (7) | 0.05 (5) | 0.21 | 0.06 | −0.04 |
| LSTM REM | 0.16 (7) | 0.10 (7) | 0.04 (6) | 0.22 | 0.14 | 0.09 |
| Ridge R = AR(12) | 0.24 (8) | 0.10 (6) | 0.07 (5) | 0.11 | −0.10 | −0.13 |
| Ridge RM | 0.23 (8) | 0.16 (6) | 0.07 (5) | 0.15 | −0.04 | −0.06 |
| Ridge RE | 0.05 (6) | 0.01 (4) | 0.05 (5) | 0.16 | −0.03 | −0.01 |
| SARIMA | 0.23 (8) | 0.11 (5) | −0.03 (3) | 0.20 | 0.03 | −0.06 |
| SARIMAX | 0.20 (7) | 0.10 (8) | 0.00 (5) | 0.24 | 0.13 | −0.02 |
| XGBoost EM | 0.16 (7) | 0.13 (7) | 0.11 (6) | 0.15 | 0.07 | 0.06 |
| Random forest EM | 0.13 (7) | 0.10 (7) | 0.13 (7) | 0.13 | 0.05 | 0.08 |
| LSTM EM | 0.15 (8) | 0.06 (5) | 0.03 (5) | 0.25 | 0.14 | 0.01 |
| Ridge EM | 0.04 (5) | −0.03 (3) | 0.05 (5) | 0.03 | 0.00 | 0.00 |
| XGBoost E | 0.05 (4) | 0.05 (5) | 0.03 (5) | 0.11 | 0.06 | 0.02 |
| Random forest E | 0.10 (6) | 0.06 (4) | 0.07 (6) | 0.08 | 0.04 | 0.07 |
| LSTM E | 0.13 (6) | 0.14 (6) | 0.08 (5) | 0.23 | 0.01 | −0.09 |
| Ridge E | −0.24 (2) | −0.18 (2) | −0.17 (4) | 0.05 | −0.14 | −0.17 |
| XGBoost M | 0.08 (7) | 0.02 (4) | −0.03 (3) | 0.07 | 0.02 | 0.04 |
| Random forest M | 0.05 (6) | 0.04 (4) | −0.02 (4) | 0.06 | 0.00 | −0.05 |
| LSTM M | 0.13 (8) | 0.03 (4) | −0.01 (4) | 0.21 | 0.12 | −0.03 |
| Ridge M | 0.06 (6) | 0.05 (5) | −0.02 (4) | 0.04 | 0.04 | −0.03 |
| XGBoost R | 0.14 (8) | 0.03 (4) | −0.05 (3) | 0.13 | −0.07 | −0.08 |
| Random forest R | 0.20 (8) | −0.01 (4) | −0.03 (3) | 0.16 | 0.04 | 0.02 |
| LSTM R | 0.20 (8) | 0.07 (6) | 0.04 (5) | 0.16 | 0.04 | −0.05 |
| XGBoost RM | 0.21 (8) | 0.06 (5) | −0.02 (4) | 0.21 | 0.08 | 0.05 |
| Random forest RM | 0.20 (8) | 0.07 (5) | 0.03 (5) | 0.19 | 0.08 | 0.02 |
| LSTM RM | 0.21 (8) | 0.07 (5) | −0.01 (4) | 0.23 | 0.15 | 0.06 |
| Climatology | −0.20 (1) | −0.19 (0) | −0.19 (1) | −0.12 | −0.13 | −0.14 |

- Random forest RE and REM have positive skill in all 8 counties at every test horizon.
- At 1 month, the simple case-history models are as good as anything else: AR(12) has the highest median skill. The tree models with RE or REM lead at 6 months.

## 2. Contrasts, test period

Pooled change in RMSE (geometric mean over counties); negative means the first option is better. Brackets give the 95% block-bootstrap interval, followed by the number of counties where the first option is better.

✱ = Holm-adjusted p < 0.05 with 100,000 bootstrap draws at both block lengths (6 and 12 months). The correction covers all 84 comparisons within a period.

| Contrast | h=1 | h=3 | h=6 | Validation (h=1 / 3 / 6) |
|---|---|---|---|---|
| XGBoost: RE vs E | −23% [−33, −15] 8/8 ✱ | −18% [−27, −11] 7/8 ✱ | −20% [−27, −14] 7/8 ✱ | −20✱ / −12✱ / −10✱ % |
| Random forest: RE vs E | −18% [−27, −11] 7/8 ✱ | −12% [−20, −8] 6/8 ✱ | −17% [−26, −10] 8/8 ✱ | −19 / −12 / −10✱ % |
| LSTM: RE vs E | −11% [−16, −6] 7/8 | −6% [−9, 0] 4/8 | −12% [−16, −7] 5/8 ✱ | +2 / −3 / −3 % |
| Ridge: RE vs E | −30% [−39, −15] 8/8 ✱ | −14% [−32, −4] 7/8 | −22% [−29, −15] 6/8 ✱ | −18 / −9 / −12 % |
| XGBoost: RE vs R | −9% [−15, +3] 6/8 | −12% [−18, +1] 6/8 | −17% [−25, −4] 6/8 | −9✱ / −14✱ / −15✱ % |
| Random forest: RE vs R | −7% [−11, +3] 6/8 | −10% [−13, +1] 6/8 | −16% [−23, −3] 6/8 | −5 / −8✱ / −11 % |
| LSTM: RE vs R | +1% [−3, +10] 3/8 | −5% [−11, +7] 4/8 | −9% [−18, +5] 4/8 | −5 / −6 / −3 % |
| XGBoost: REM vs RE | +1% [−6, +5] 4/8 | −1% [−5, +3] 6/8 | +4% [−3, +8] 2/8 | +1 / −2 / −4 % |
| Random forest: REM vs RE | +1% [−3, +3] 3/8 | −1% [−2, +1] 4/8 | +2% [−1, +5] 3/8 | −1 / +1 / 0 % |
| LSTM: REM vs RE | +4% [−1, +7] 2/8 | +3% [−5, +8] 5/8 | +7% [−2, +14] 6/8 | −5 / −8 / −9 % |
| XGBoost: EM vs E | −13% [−24, −6] 8/8 ✱ | −15% [−23, −8] 7/8 ✱ | −12% [−23, −4] 6/8 | −9 / −9 / −10 % |
| Random forest: EM vs E | −8% [−18, 0] 5/8 | −10% [−16, −7] 7/8 ✱ | −11% [−19, −5] 6/8 ✱ | −9 / −5 / −5✱ % |
| LSTM: EM vs E | −6% [−10, −1] 5/8 | 0% [−3, +8] 2/8 | −2% [−8, +3] 4/8 | −4 / −10 / −6 % |
| XGBoost: RM vs R | −4% [−15, +4] 5/8 | −8% [−13, −3] 6/8 | −2% [−8, +5] 4/8 | −7 / −11 / −9 % |
| Random forest: RM vs R | −2% [−7, +3] 7/8 | −6% [−8, −2] 8/8 | −3% [−5, +3] 5/8 | −2 / −6 / −5 % |
| LSTM: RM vs R | +1% [−2, +12] 2/8 | −1% [−4, +6] 4/8 | −1% [−4, +4] 4/8 | −10 / −14 / −9 % |
| XGBoost: M vs E | −7% [−25, +5] 5/8 | −10% [−25, 0] 5/8 | −2% [−20, +14] 3/8 | −1 / −4 / −1 % |
| Random forest: M vs E | −1% [−19, +12] 3/8 | −5% [−17, +4] 3/8 | 0% [−16, +14] 3/8 | −5 / −2 / +2 % |
| LSTM: M vs E | −7% [−12, +3] 3/8 | −1% [−7, +8] 3/8 | −3% [−15, +8] 3/8 | 0 / −6 / −7 % |
| XGBoost RE vs AR(12) | −3% [−9, +15] 4/8 | −2% [−12, +21] 4/8 | −8% [−17, +11] 5/8 | −14✱ / −19 / −23 % |
| XGBoost RE vs SARIMAX | −3% [−7, +12] 4/8 | −1% [−9, +12] 4/8 | −20% [−29, +1] 7/8 | +3 / −1 / −12 % |
| Random forest RE vs AR(12) | −1% [−6, +10] 2/8 | −2% [−10, +14] 4/8 | −10% [−18, +4] 5/8 | −11 / −18✱ / −23 % |
| Random forest RE vs SARIMAX | −1% [−6, +9] 3/8 | 0% [−7, +7] 5/8 | −21% [−29, −4] 7/8 | +6 / −1 / −13 % |
| SARIMAX vs SARIMA | +1% [−7, +11] 5/8 | −7% [−14, +11] 6/8 | 0% [−4, +7] 4/8 | −4 / −8 / −3 % |
| LSTM E vs Ridge E | −42% [−58, −10] 8/8 | −25% [−37, −13] 8/8 ✱ | −47% [−56, −5] 7/8 | −27 / −17 / −12 % |

- **RE vs E** is negative for every model at every test horizon.
- **RE vs R** (does environment add to case history?) favors RE in the tree models by 7–17%, but no test-period result survives the correction. It was significant for XGBoost at every horizon in validation.
- **Media alone vs environment alone (M vs E)** shows no significant difference for any model.
- **Against the baselines,** the tree models' largest edge is over SARIMAX at 6 months: about 20%, in 7 of 8 counties. It is not significant after correction.
- **Significance is sensitive to bootstrap settings in borderline cases.** The standard table (4,000 draws) also marks XGBoost RM vs R at 3 months and LSTM E vs Ridge E at 1 month. Neither holds at both block lengths, so neither is marked here.

## 3. Which environmental groups matter

Change in test RMSE for the RE feature set when a group is removed and the model is retrained (ablation), or when its values are shuffled (permutation). Positive means the group helps.

**XGBoost RE**

| Group | Ablation h=1 | h=3 | h=6 | Permutation h=1 | h=3 | h=6 |
|---|---|---|---|---|---|---|
| precipitation | +2% | +6% | +12% | +13% | +16% | +26% |
| weather | 0% | +2% | +2% | +3% | +4% | +2% |
| air_quality | +1% | +1% | +2% | +2% | +4% | +3% |
| wildfire | +3% | +2% | −2% | +9% | +3% | 0% |
| case_history | n/a | n/a | n/a | +65% | +38% | +38% |

**LSTM RE**

| Group | Ablation h=1 | h=3 | h=6 | Permutation h=1 | h=3 | h=6 |
|---|---|---|---|---|---|---|
| precipitation | +4% | +3% | +8% | +4% | +4% | +10% |
| weather | −2% | −2% | −2% | +9% | +8% | +8% |
| air_quality | +2% | +1% | +3% | +5% | +5% | +3% |
| wildfire | 0% | 0% | −2% | −2% | −3% | −5% |
| case_history | n/a | n/a | n/a | +27% | +17% | +17% |

- Precipitation is the only group that matters clearly under both methods. Without it, 6-month error rises by 12% for XGBoost and 8% for the LSTM.
- The LSTM relies on weather when it is present, but does no worse when retrained without it.
- **Wildfire breaks the ridge model.** Shuffling wildfire lowers Ridge RE error by 18–42%. A likely reason is extrapolation: monthly acres burned reach 534,654 in 2024, against a maximum of 138,912 in 2011–2020. This explains much of Ridge's poor E and RE results, so those should not be read as evidence about the environment in general.

## 4. Case-data delay

Pooled skill vs seasonal naive in the test period, for case data delayed by 0 / 1 / 3 months. These are pooled values, so they differ slightly from the medians in section 1. The LSTM was not run at other delays.

| Model | h=1 | h=3 | h=6 |
|---|---|---|---|
| XGBoost RE | 0.37 / 0.24 / 0.15 | 0.15 / 0.13 / 0.13 | 0.15 / 0.15 / 0.14 |
| Random forest RE | 0.34 / 0.23 / 0.13 | 0.15 / 0.12 / 0.12 | 0.17 / 0.17 / 0.17 |
| XGBoost EM | 0.21 / 0.15 / 0.10 | 0.12 / 0.09 / 0.06 | 0.08 / 0.07 / 0.06 |
| Random forest EM | 0.19 / 0.14 / 0.09 | 0.12 / 0.10 / 0.09 | 0.12 / 0.11 / 0.10 |
| Ridge R | 0.38 / 0.22 / 0.11 | 0.13 / 0.11 / 0.08 | 0.08 / 0.08 / 0.06 |
| SARIMAX | 0.37 / 0.22 / 0.09 | 0.18 / 0.12 / 0.05 | −0.03 / −0.05 / −0.08 |

- Delay matters most for 1-month forecasts. At 3 and 6 months, the tree models with RE barely change.
- RE stays ahead of E at every delay for Ridge, random forest and XGBoost.
- EM changes with the delay even though it uses no case-history inputs, because a longer delay also leaves fewer recent outcomes to train on.

## 5. Pesticide, if it were available on time

The variant adds fungicide and rodenticide use at the forecast month. Real data arrive 24–35 months late, so this is not a usable forecast.

- **E models, test:** error falls by 2–7% for XGBoost and 4–8% for the LSTM. The random forest changes by about 2% or less.
- **RE models, test:** changes are small and mixed, from −5% to +3% outside Ridge (Ridge ranges from −1% to +12%).
- **Validation:** no gain for the tree models (within about 1%), and the LSTM E model gets worse. The test-period gain is therefore not consistent.
- These changes are descriptive; no significance test was run on them.

## 6. Comparison with the October study

The October study (`env_main_tuned`) used a rolling 120-month window on data from 2001, without media or the random forest.

| XGBoost | October h=1 / 3 / 6 | Unified h=1 / 3 / 6 |
|---|---|---|
| RE median test skill | 0.22 / 0.14 / 0.19 | 0.23 / 0.13 / 0.18 |
| RE vs E, pooled | −20 / −17 / −19 % | −23 / −18 / −20 % |

- The main conclusions do not depend on the longer history.
- **One October statement no longer holds:** XGBoost RE was the only model with positive median skill at every horizon in both periods. In the unified study several models meet that bar, including random forest RE and REM.

## 7. Caveats

- **Both studies use the same test years.** The unified test is not independent confirmation of October, whose test results were already known when this study was designed.
- **2021–2024 is unusual.** It includes COVID-era changes in testing and reporting, and very large fire values.
- **Small samples.** There are 8 counties and 48 target months per horizon.
- **The media signal is one shared series,** the same for every county, so it cannot explain differences between counties. Articles and tweets were selected by search term, not by location, so it is not limited to California.
- **Media are used with no delay.** This assumes news and Twitter data for the forecast month are available when the forecast is made.
- **Validation skill is mildly optimistic** for the tuned models, because tuning used validation targets.
- Everything here is predictive, not causal.

## 8. Files and commands

All outputs are in `results/env/studies/env_unified/`, which git ignores:

- `main_comparison_env_unified_test/` and `..._validation/`: skill and contrast tables
- `pooled_significance/`: standard table; `robustness/` holds the 100,000-draw tables
- `importance/`: ablation, permutation importance, case delay, weather split
- `figures/`, `tuning/`, `dashboard_export/`

```
python scripts/env_run_all.py --config configs/env_unified.json --test
python scripts/env_pooled_significance.py . --name env_unified --block 6 --draws 100000 --out results/env/studies/env_unified/pooled_significance/robustness
python scripts/env_pooled_significance.py . --name env_unified --block 12 --draws 100000 --out results/env/studies/env_unified/pooled_significance/robustness
```

The ✱ marks use p = (count + 1) / (draws + 1) per tail before the Holm correction, so that no p-value is exactly zero. The script's own `p_holm` column does not apply this adjustment.
