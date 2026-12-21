# Model card: licence-open-next-month

## Intended use
Rank Victorian suburbs by the probability that **at least one genuinely new liquor licence appears next month**, to support market scanning
and planning. It is a descriptive model of licence-register activity. **Do not** use it to target, penalise or make decisions about individual
businesses, licensees or suburbs.

## Data
P01 gold Parquet (licence history inferred from monthly snapshots), ABS population by council. 93,442 suburb-month rows
(suburbs with at least one active licence), data hash `b118abe81c5b4a04`. Label: new licence in month t+1 (not the 2022-01 cohort, not a
return, not the 2022-11 re-issue wave, not the 2022-08 opening wave); labels never span a month without a source file.

## Metrics (test months 2026-06 to 2026-11, prevalence 4.8%)
| Model | PR-AUC | ROC-AUC | Brier | Log loss |
|---|---|---|---|---|
| same_month_last_year | 0.099 | 0.610 | 0.0754 | 1.0421 |
| rolling_12m_rate | 0.294 | 0.818 | 0.0424 | 0.2630 |
| logistic_regression | 0.358 | 0.861 | 0.0381 | 0.1474 |
| random_forest | 0.365 | 0.879 | 0.0373 | 0.1393 |
| lightgbm_raw | 0.356 | 0.879 | 0.0376 | 0.1400 |
| lightgbm_calibrated | 0.356 | 0.879 | 0.0375 | 0.1390 |

The served model is the Platt-calibrated LightGBM. Its PR-AUC is 0.356 (95% CI 0.292 to 0.420), a gain over the rolling-rate baseline of
+0.032 to +0.071. It is statistically indistinguishable from logistic regression
(-0.021 to +0.014) and slightly worse than a random forest
(-0.016 to -0.002). LightGBM was kept for native TreeSHAP explanations and fast scoring, not
because it won. Validation PR-AUC of the served model: 0.385.
Calibration (test): ECE 0.0066 after Platt scaling vs 0.0090 before (see `figures/reliability.png`).

## Subgroups (test)
| Area | Rows | Prevalence | PR-AUC | Brier |
|---|---|---|---|---|
| Metro | 4,155 | 8.6% | 0.401 | 0.0632 |
| Regional | 6,796 | 2.5% | 0.248 | 0.0219 |

Regional suburbs have a much lower base rate, so PR-AUC is lower there and not directly comparable with metro.

## What drives predictions (mean absolute SHAP, log-odds)
| Feature | Mean abs SHAP |
|---|---|
| n_total | 0.824 |
| n_1 | 0.198 |
| n_4 | 0.092 |
| capacity_k | 0.075 |
| d12 | 0.066 |
| log_pop | 0.056 |
| n_6 | 0.048 |
| n_3 | 0.044 |
| d6 | 0.039 |
| new12 | 0.034 |

These are associations in the data. Total stock and hospitality stock rise with suburb size, so the model largely learns "bigger suburbs get more new licences".

## Limitations
- Short history (about 4.5 years) and four unexplained publisher events (2022-07/08 turbulence, 2022-11 re-issue, 2026-04 recode).
- Months without a source file (2022-05, 2024-05, 2025-03) are skipped; labels around them are not used.
- Month-level event timing; a licence appearing in the register is not the same as a venue opening.
- Council population is a constant (2025), so it carries no time signal.
- Not validated outside Victoria or for individual premises.

## Monitoring and retraining
PSI and KS per feature against the training window (calendar features excluded), label-delay-aware rolling Brier, and the rule: retrain when
3+ features exceed PSI 0.25 for 2 consecutive months, or the rolling Brier exceeds 1.2x the validation Brier. On the real test months the rule
raised 0 alerts; with a planted shift it fired in 2026-11.
