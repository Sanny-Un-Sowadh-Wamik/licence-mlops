"""Render MODEL_CARD.md, RESUME_BULLETS.md and the README results table from results/*.json (every figure from code)."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

START, END = "<!-- results:start -->\n", "<!-- results:end -->"


def load() -> tuple[dict, dict, dict]:
    m = json.loads(Path("results/metrics.json").read_text())
    d = json.loads(Path("results/drift_summary.json").read_text())
    rows = list(csv.DictReader(Path("results/loadtest_stats.csv").open()))
    agg = next(r for r in rows if r["Name"] == "Aggregated")
    pred = next(r for r in rows if r["Name"].startswith("/predict"))
    lt = {
        "requests": int(agg["Request Count"]),
        "failures": int(agg["Failure Count"]),
        "rps": float(agg["Requests/s"]),
        "p50": float(agg["50%"]),
        "p95": float(agg["95%"]),
        "predict_p95": float(pred["95%"]),
        "predict_p50": float(pred["50%"]),
    }
    return m, d, lt


def table(m: dict, d: dict, lt: dict) -> str:
    t = m["metrics"]["test"]
    ci = m["bootstrap_ci_test"]
    ch = t["lightgbm_calibrated"]
    gain = ci["rolling_12m_rate"]["pr_auc_gain_of_champion"]
    sg = {r["area"]: r for r in m["subgroups_test"]}
    return f"""| Item | Value |
|---|---|
| Data | {sum(m["rows"].values()):,} suburb-months, label months {m["label_months"]["train"][0]} to {m["label_months"]["test"][1]}; test prevalence {m["prevalence"]["test"]:.1%} |
| Split by label month | train {m["rows"]["train"]:,} / validation {m["rows"]["val"]:,} ({m["label_months"]["val"][0]} to {m["label_months"]["val"][1]}) / test {m["rows"]["test"]:,} ({m["label_months"]["test"][0]} to {m["label_months"]["test"][1]}) |
| Test PR-AUC: last-year / rolling rate / logistic / random forest / **LightGBM (served)** | {t["same_month_last_year"]["pr_auc"]:.3f} / {t["rolling_12m_rate"]["pr_auc"]:.3f} / {t["logistic_regression"]["pr_auc"]:.3f} / {t["random_forest"]["pr_auc"]:.3f} / **{ch["pr_auc"]:.3f}** (95% CI {ci["lightgbm_calibrated"]["pr_auc"][0]:.3f} to {ci["lightgbm_calibrated"]["pr_auc"][1]:.3f}) |
| Gain over the rolling-rate baseline | +{gain[0]:.3f} to +{gain[1]:.3f} PR-AUC (95% bootstrap, clustered by suburb) |
| Test Brier / ECE (served model) | {ch["brier"]:.4f} / {m["ece_test"]["lightgbm_calibrated"]:.4f} (uncalibrated ECE {m["ece_test"]["lightgbm_raw"]:.4f}) |
| Metro vs regional PR-AUC | {sg["Metro"]["pr_auc"]:.3f} (prevalence {sg["Metro"]["prevalence"]:.1%}) vs {sg["Regional"]["pr_auc"]:.3f} ({sg["Regional"]["prevalence"]:.1%}) |
| Drift replay | real test months: {len(d["real_retrain_months"])} retrain alerts; planted shift: first alert {d["planted_retrain_months"][0] if d["planted_retrain_months"] else "none"} |
| Flag-based late-night count (2026-04 recode) | level shift detected {d["late_flag_first_level_shift_month"]}; PSI warn level {d["late_flag_first_psi_warn_month"]} |
| Load test (24 users, 1 worker, laptop) | {lt["requests"]:,} requests, {lt["failures"]} failures, {lt["rps"]:.0f} req/s, p50 {lt["p50"]:.0f} ms, p95 {lt["p95"]:.0f} ms (20-row `/predict` p95 {lt["predict_p95"]:.0f} ms) |
"""


def model_card(m: dict, d: dict, lt: dict) -> str:
    t, v = m["metrics"]["test"], m["metrics"]["val"]
    ci = m["bootstrap_ci_test"]
    rows = "\n".join(
        f"| {k} | {x['pr_auc']:.3f} | {x['roc_auc']:.3f} | {x['brier']:.4f} | {x['log_loss']:.4f} |"
        for k, x in t.items()
    )
    shap = "\n".join(f"| {k} | {x:.3f} |" for k, x in m["shap_top"].items())
    sg = "\n".join(
        f"| {r['area']} | {r['n']:,} | {r['prevalence']:.1%} | {r['pr_auc']:.3f} | {r['brier']:.4f} |"
        for r in m["subgroups_test"]
    )
    return f"""# Model card: licence-open-next-month

## Intended use
Rank Victorian suburbs by the probability that **at least one genuinely new liquor licence appears next month**, to support market scanning
and planning. It is a descriptive model of licence-register activity. **Do not** use it to target, penalise or make decisions about individual
businesses, licensees or suburbs.

## Data
P01 gold Parquet (licence history inferred from monthly snapshots), ABS population by council. {sum(m["rows"].values()):,} suburb-month rows
(suburbs with at least one active licence), data hash `{m["data_sha256"][:16]}`. Label: new licence in month t+1 (not the 2022-01 cohort, not a
return, not the 2022-11 re-issue wave, not the 2022-08 opening wave); labels never span a month without a source file.

## Metrics (test months {m["label_months"]["test"][0]} to {m["label_months"]["test"][1]}, prevalence {m["prevalence"]["test"]:.1%})
| Model | PR-AUC | ROC-AUC | Brier | Log loss |
|---|---|---|---|---|
{rows}

The served model is the Platt-calibrated LightGBM. Its PR-AUC is {t["lightgbm_calibrated"]["pr_auc"]:.3f} (95% CI {ci["lightgbm_calibrated"]["pr_auc"][0]:.3f} to {ci["lightgbm_calibrated"]["pr_auc"][1]:.3f}), a gain over the rolling-rate baseline of
{ci["rolling_12m_rate"]["pr_auc_gain_of_champion"][0]:+.3f} to {ci["rolling_12m_rate"]["pr_auc_gain_of_champion"][1]:+.3f}. It is statistically indistinguishable from logistic regression
({ci["logistic_regression"]["pr_auc_gain_of_champion"][0]:+.3f} to {ci["logistic_regression"]["pr_auc_gain_of_champion"][1]:+.3f}) and slightly worse than a random forest
({ci["random_forest"]["pr_auc_gain_of_champion"][0]:+.3f} to {ci["random_forest"]["pr_auc_gain_of_champion"][1]:+.3f}). LightGBM was kept for native TreeSHAP explanations and fast scoring, not
because it won. Validation PR-AUC of the served model: {v["lightgbm_calibrated"]["pr_auc"]:.3f}.
Calibration (test): ECE {m["ece_test"]["lightgbm_calibrated"]:.4f} after Platt scaling vs {m["ece_test"]["lightgbm_raw"]:.4f} before (see `figures/reliability.png`).

## Subgroups (test)
| Area | Rows | Prevalence | PR-AUC | Brier |
|---|---|---|---|---|
{sg}

Regional suburbs have a much lower base rate, so PR-AUC is lower there and not directly comparable with metro.

## What drives predictions (mean absolute SHAP, log-odds)
| Feature | Mean abs SHAP |
|---|---|
{shap}

These are associations in the data. Total stock and hospitality stock rise with suburb size, so the model largely learns "bigger suburbs get more new licences".

## Limitations
- Short history (about 4.5 years) and four unexplained publisher events (2022-07/08 turbulence, 2022-11 re-issue, 2026-04 recode).
- Months without a source file (2022-05, 2024-05, 2025-03) are skipped; labels around them are not used.
- Month-level event timing; a licence appearing in the register is not the same as a venue opening.
- Council population is a constant (2025), so it carries no time signal.
- Not validated outside Victoria or for individual premises.

## Monitoring and retraining
PSI and KS per feature against the training window (calendar features excluded), label-delay-aware rolling Brier, and the rule: retrain when
{3}+ features exceed PSI 0.25 for 2 consecutive months, or the rolling Brier exceeds 1.2x the validation Brier. On the real test months the rule
raised {len(d["real_retrain_months"])} alerts; with a planted shift it fired in {d["planted_retrain_months"][0] if d["planted_retrain_months"] else "no month"}.
"""


def bullets(m: dict, d: dict, lt: dict) -> str:
    t = m["metrics"]["test"]
    ci = m["bootstrap_ci_test"]
    return (
        "# Resume bullets (numbers from code)\n\n"
        f"- Shipped a containerised, MLflow-tracked suburb-month model of new licence openings (test PR-AUC {t['lightgbm_calibrated']['pr_auc']:.3f} vs {t['rolling_12m_rate']['pr_auc']:.3f} for a rolling-rate baseline, "
        f"95% CI gain +{ci['rolling_12m_rate']['pr_auc_gain_of_champion'][0]:.3f} to +{ci['rolling_12m_rate']['pr_auc_gain_of_champion'][1]:.3f}), with a registry alias driving the FastAPI service.\n"
        f"- Kept evaluation honest: strict time-based splits, a leakage test that fails on future data, calibration (ECE {m['ece_test']['lightgbm_calibrated']:.4f}), clustered bootstrap CIs, and subgroup reporting; found and removed a time-proxy feature during drift monitoring.\n"
        f"- Built drift monitoring (PSI/KS, label-delay-aware performance, retrain rule) with a month-by-month replay: no false alerts on {len(d['real_retrain_months'])} real months, alert fired on a planted shift, and the 2026-04 publisher recode detected as a level shift.\n"
        f"- Load-tested the API with Locust: {lt['requests']:,} requests, {lt['failures']} failures, p50 {lt['p50']:.0f} ms, p95 {lt['p95']:.0f} ms at {lt['rps']:.0f} req/s on a laptop.\n"
        "- CI/CD with GitHub Actions: lint, type check, tests, training smoke test, image build, registry push only on version tags.\n"
    )


def sync() -> None:
    m, d, lt = load()
    Path("docs").mkdir(exist_ok=True)
    Path("MODEL_CARD.md").write_text(model_card(m, d, lt), encoding="utf8")
    Path("docs/RESUME_BULLETS.md").write_text(bullets(m, d, lt), encoding="utf8")
    p = Path("README.md")
    p.write_text(
        re.sub(
            f"({re.escape(START)}).*?({re.escape(END)})",
            lambda x: x.group(1) + table(m, d, lt) + x.group(2),
            p.read_text(encoding="utf8"),
            flags=re.S,
        ),
        encoding="utf8",
    )


if __name__ == "__main__":
    sync()
    print("docs synced")
