# Decisions

## ADR-001: Label definition (2026-12-22)
y = at least one new licence (not left-censored, not a return, not the 2022-11 re-issue wave) in suburb s in month t+1; rows exist only when t and t+1
are observed snapshots, the suburb is active at t, and t+1 is not 2022-08 (publisher opening wave). Labels start 2022-02.

## ADR-002: Late-night features (2026-12-22)
Models use the count of licences held under the three "Late night" categories (stable). The flag-based `trades_after_11pm` count breaks at 2026-04 (publisher
recode) and is monitored only.

## ADR-003: Remove `suburb_age_m` (2026-12-22)
The drift replay flagged it (PSI 4.1): for suburbs present since the first snapshot it equals the calendar month, i.e. a time index. Removing it left test
PR-AUC at 0.356 (identical to three decimals), so it was dead weight and a drift hazard. The registry was reset and the model retrained.

## ADR-004: Calendar features are not drift-tested (2026-12-22)
Month-of-year is deterministic; a one-month window always differs from an all-year reference. Monitored features exclude `moy_*`, `post_july`, `metro` and
`log_pop`. The reference window is the training rows with a full 12-month history (the first 12 months have NaN lags by construction).

## ADR-005: Platt scaling, not isotonic (2026-12-22)
Isotonic regression collapsed distinct scores into plateaus and lowered PR-AUC (0.356 to 0.324); Platt scaling is monotonic and keeps ranking, with lower ECE.

## ADR-006: Serve LightGBM although a random forest is marginally better (2026-12-22)
On test the random forest beats LightGBM by 0.003 to 0.017 PR-AUC (95% CI); on validation the order is the same by 0.002. LightGBM is served for native TreeSHAP and
speed; this is stated in the model card. Champion promotion compares validation PR-AUC and ties go to the newer version.

## ADR-007: No Evidently or SHAP packages (2026-12-22)
Both pull heavy dependencies for little gain here. PSI/KS are about 30 lines and tested; TreeSHAP is available natively in LightGBM (`pred_contrib`).

## ADR-008: Container files untested locally (2026-12-22)
Docker is not installed on the development machine. The Dockerfile and compose file follow the service as run locally; CI builds the image on every push and
pushes to GHCR only on a version tag.
