"""Drift monitoring: PSI/KS per feature, label-delay-aware performance, retrain rule, month-by-month replay."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, brier_score_loss

PSI_WARN, PSI_ALERT = 0.10, 0.25
RETRAIN_MIN_FEATURES = 3  # >= this many features above PSI_ALERT ...
RETRAIN_CONSECUTIVE_MONTHS = 2  # ... for this many consecutive months
LEVEL_SHIFT = 0.25  # month-over-month change of an aggregate count that counts as a level shift
RETRAIN_BRIER_RATIO = 1.20  # or rolling Brier above 1.2 x the validation Brier


def psi(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> float:
    """Population stability index with reference-quantile bins (NaN is its own bin)."""
    ref, cur = np.asarray(ref, float), np.asarray(cur, float)
    r_nan, c_nan = np.isnan(ref).mean(), np.isnan(cur).mean()
    r, c = ref[~np.isnan(ref)], cur[~np.isnan(cur)]
    if len(r) < 20 or len(c) < 20:
        return float("nan")
    edges = np.unique(np.quantile(r, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:  # near-constant feature: compare share at the modal value
        edges = np.array([-np.inf, np.median(r), np.inf])
    edges[0], edges[-1] = -np.inf, np.inf
    rp = np.histogram(r, edges)[0] / len(r) * (1 - r_nan)
    cp = np.histogram(c, edges)[0] / len(c) * (1 - c_nan)
    rp, cp = np.append(rp, r_nan), np.append(cp, c_nan)
    eps = 1e-4
    rp, cp = np.clip(rp, eps, None), np.clip(cp, eps, None)
    return float(np.sum((cp - rp) * np.log(cp / rp)))


def ks_p(ref: np.ndarray, cur: np.ndarray) -> float:
    r, c = np.asarray(ref, float), np.asarray(cur, float)
    r, c = r[~np.isnan(r)], c[~np.isnan(c)]
    return float(stats.ks_2samp(r, c).pvalue) if len(r) > 20 and len(c) > 20 else float("nan")


def drift_table(ref: pd.DataFrame, cur: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    rows = []
    for f in features:
        p = psi(ref[f].to_numpy(), cur[f].to_numpy())
        rows.append(
            {
                "feature": f,
                "psi": p,
                "ks_p": ks_p(ref[f].to_numpy(), cur[f].to_numpy()),
                "status": "alert" if p > PSI_ALERT else "warn" if p > PSI_WARN else "ok",
            }
        )
    return pd.DataFrame(rows)


def replay(
    ref: pd.DataFrame,
    panel: pd.DataFrame,
    score_fn,
    features: list[str],
    monitored: list[str],
    start_label_month: str,
    val_brier: float,
    window: int = 3,
) -> pd.DataFrame:
    """Month-by-month replay. At label month L the features for t = L-1 are scored immediately; labels for L become
    available only after L, so performance at L uses rows scored in L-1... (label-delay-aware: a month's labels are
    scored one step later). Drift is measured on the trailing `window` months of features."""
    months = sorted(m for m in panel["label_month"].unique() if m >= start_label_month)
    out = []
    consecutive = 0
    for i, m in enumerate(months):
        trailing = panel[panel["label_month"].isin(months[max(0, i - window + 1) : i + 1])]
        dt = drift_table(ref, trailing, monitored)
        n_alert = int((dt["psi"] > PSI_ALERT).sum())
        consecutive = consecutive + 1 if n_alert >= RETRAIN_MIN_FEATURES else 0
        # performance on months whose labels are already known (strictly before m: one-month delay)
        known = panel[panel["label_month"].isin(months[max(0, i - window) : i])]
        brier = pr = np.nan
        if len(known) > 50 and known["y"].sum() > 0:
            p = score_fn(known)
            brier, pr = brier_score_loss(known["y"], np.clip(p, 0, 1)), average_precision_score(known["y"], p)
        retrain = consecutive >= RETRAIN_CONSECUTIVE_MONTHS or (
            not np.isnan(brier) and brier > RETRAIN_BRIER_RATIO * val_brier
        )
        out.append(
            {
                "label_month": m,
                "features_in_alert": n_alert,
                "max_psi": float(dt["psi"].max()),
                "worst_feature": dt.sort_values("psi", ascending=False)["feature"].iloc[0],
                "rolling_brier": brier,
                "rolling_pr_auc": pr,
                "retrain": bool(retrain),
            }
        )
    return pd.DataFrame(out)


def plant_shift(panel: pd.DataFrame, months: list[str], factor: float = 2.0) -> pd.DataFrame:
    """Planted covariate shift: inflate hospitality stock, totals and recent openings in the given label months."""
    p = panel.copy()
    m = p["label_month"].isin(months)
    for c in ("n_1", "n_total", "new6", "new12", "council_new6", "council_new12", "council_n"):
        p.loc[m, c] = p.loc[m, c] * factor
    return p
