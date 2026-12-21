# P06 plan (written before building)

## Scope
Predict, per suburb and month, the probability that **one or more genuinely new licences appear next month**; then run it like a
production service: reproducible pipeline, MLflow tracking and registry, calibrated probabilities, a FastAPI service, container files,
CI/CD, drift monitoring with a replayed month-by-month simulation, and a load test. The model is modest by design; the engineering is
the deliverable.

## Label (defined before modelling; recorded in DECISIONS.md)
`y(s, t) = 1` if suburb `s` has at least one **new** licence in month `t+1`: an `opened` event that is not left-censored (not the
2022-01 cohort), not a reopening, and not part of the 2022-11 re-issue wave. Rows exist only when months `t` and `t+1` are both
observed snapshots (so a label never spans a missing file), the suburb has at least one active licence at `t`, and label month
`t+1` is not the 2022-08 opening wave. Labels start with `t+1 = 2022-02`.

## Features (all computed from data at or before `t`)
Active licences by category group, late-night **category** licences (stable across the 2026-04 recode), capacity, 3/6/12-month net change
in stock, new/left counts over 3/6/12 months, council-level and 5-nearest-suburb recent openings, calendar (cyclic month, post-July),
metro/regional, council population (ABS ERP, constant). The flag-based late-night count is **not** a model feature (it breaks in
2026-04); it is monitored for drift instead, which gives the monitoring a real regime change to detect.

## Evaluation protocol
Time-based split by label month: train, then 6 validation months, then the latest 6 as test (no random splits). Baselines first:
same month last year, rolling 12-month opening rate, logistic regression. Then LightGBM and random forest. Metrics: PR-AUC (average
precision, the headline because positives are rare), Brier score, log loss, ROC-AUC; reliability curves; isotonic calibration fitted on
validation only. Bootstrap CIs (clustered by suburb, 500 draws) on test; metro vs regional subgroup metrics. SHAP via LightGBM's native
TreeSHAP (`pred_contrib`); associations are not causes.

## MLOps
MLflow tracking (SQLite backend) and model registry with alias `champion`; deterministic seeds; SHA-256 of the panel logged with every run;
Makefile pipeline. FastAPI `/predict`, `/predict/suburb`, `/health`, `/model`, pydantic validation, model loaded from the registry alias,
request/prediction log. Dockerfile and compose (not buildable on this Mac: Docker is not installed; CI builds the image). GitHub Actions:
lint, mypy, tests, training smoke test on synthetic data, image build, push to GHCR only on a version tag.

## Monitoring
PSI and KS per feature versus the training window; label-delay-aware rolling performance (a month's labels arrive one month later);
a documented retrain rule; a month-by-month replay over the test period; and a **planted shift** (a known feature shifted) that must raise
an alert. Real regime change: the 2026-04 late-night recode appears in the monitored flag-based feature. Load test with Locust: p50/p95
latency and throughput on the local service.

## Test strategy
Leakage tests (features unchanged if future events change; split ordering), label tests on synthetic events, API tests with a tiny model
fixture, PSI/KS unit tests, drift-replay test with a planted shift, registry alias test against a temporary MLflow store.

## Review gate
Run everything, read the model card for claims not backed by numbers, check calibration plot and subgroup table, fix, commit.
