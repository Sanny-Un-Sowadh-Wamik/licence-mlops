# Predicting where new liquor licences appear, with MLOps

![drift replay](figures/drift_replay.png)

A deliberately modest model wrapped in real engineering: for every Victorian suburb and month, the probability that **at least one genuinely
new liquor licence appears next month**. The deliverable is the pipeline around it: a leakage-tested panel, honest time-based evaluation,
calibrated probabilities, MLflow tracking and registry, a FastAPI service driven by the registry alias, container files, CI/CD, drift
monitoring with a month-by-month replay, and a load test. Built on the [P01 lakehouse](https://github.com/Sanny-Un-Sowadh-Wamik/liquor-licence-lakehouse).

## Results

<!-- results:start -->
| Item | Value |
|---|---|
| Data | 93,442 suburb-months, label months 2022-02 to 2026-11; test prevalence 4.8% |
| Split by label month | train 71,536 / validation 10,955 (2025-12 to 2026-05) / test 10,951 (2026-06 to 2026-11) |
| Test PR-AUC: last-year / rolling rate / logistic / random forest / **LightGBM (served)** | 0.099 / 0.294 / 0.358 / 0.365 / **0.356** (95% CI 0.292 to 0.420) |
| Gain over the rolling-rate baseline | +0.032 to +0.071 PR-AUC (95% bootstrap, clustered by suburb) |
| Test Brier / ECE (served model) | 0.0375 / 0.0066 (uncalibrated ECE 0.0090) |
| Metro vs regional PR-AUC | 0.401 (prevalence 8.6%) vs 0.248 (2.5%) |
| Drift replay | real test months: 0 retrain alerts; planted shift: first alert 2026-11 |
| Flag-based late-night count (2026-04 recode) | level shift detected 2026-05; PSI warn level 2026-08 |
| Load test (24 users, 1 worker, laptop) | 18,584 requests, 0 failures, 482 req/s, p50 16 ms, p95 32 ms (20-row `/predict` p95 33 ms) |
<!-- results:end -->

The table is generated from `results/*.json` by `make docs`; a test fails if it drifts. Full detail: [MODEL_CARD.md](MODEL_CARD.md).

| Calibration | Precision-recall | Drivers (SHAP) |
|---|---|---|
| ![reliability](figures/reliability.png) | ![pr](figures/pr_curve.png) | ![shap](figures/shap.png) |

## Architecture

```mermaid
flowchart LR
  G[(P01 gold Parquet)] --> P[panel.py<br/>suburb-month features, label t+1]
  P --> T[train.py<br/>baselines, LightGBM, calibration]
  T --> M[(MLflow tracking + registry<br/>alias champion)]
  M --> A[FastAPI service<br/>/predict /suburbs/key/score /health /model]
  A --> L[(request log)]
  P --> R[monitor.py<br/>PSI/KS, delayed labels, retrain rule]
  L --> R
  R -->|alert| T
```

## Run it

```bash
make setup
make train          # panel -> models -> MLflow (SQLite) -> registry alias champion
make serve          # http://127.0.0.1:8000/docs
make test lint typecheck
make drift loadtest # replay and Locust (service must be running for loadtest)
```
`docker compose up` starts an MLflow server and the API (files provided; Docker is not installed on the development Mac, so the image
build is exercised by CI, not locally).

## Engineering notes

- **Label discipline.** The label, and every exclusion (cohort, returns, re-issue wave, missing files, 2022-08 wave), was written down before modelling in `docs/PLAN.md` and `DECISIONS.md`.
- **No leakage, tested.** A test fails if any feature at month t changes when events after t change; splits are chronological by label month.
- **A flaw found by monitoring.** The first feature set included "months since the suburb first appeared", which is a calendar proxy. The replay flagged it as drifting; removing it left accuracy unchanged (test PR-AUC 0.356 either way), so it had only been adding fragility.
- **Calibration over accuracy theatre.** Sigmoid scaling (monotonic, keeps the ranking) fitted on validation only; ECE is reported.
- **Honest model comparison.** LightGBM is statistically level with logistic regression and slightly behind a random forest on test; it is served for TreeSHAP and speed, and the model card says so.
- **Real regime change as a monitoring test.** The publisher's 2026-04 recode inflates the flag-based late-night count; it is excluded from the model and monitored instead (level-shift check catches it the month it happens; PSI only warns months later).

## Limitations

About 4.5 years of history; month-level event timing; labels exclude months around missing files; three publisher anomalies; no causal claims; not validated outside Victoria; the Docker image is built in CI, not here; the load test is single-worker on a laptop.

## Next

Scheduled retraining job with the retrain rule wired to the P01 monthly DAG; feature store snapshot per month; shadow deployment of a random forest challenger.

Code: MIT. Data: see [DATA_SOURCES.md](DATA_SOURCES.md).
