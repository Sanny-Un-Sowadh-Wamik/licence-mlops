"""Metrics, calibration curves, clustered bootstrap and subgroup tables."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score


def metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return {
        "pr_auc": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p)),
        "prevalence": float(np.mean(y)),
        "n": int(len(y)),
    }


def reliability(y: np.ndarray, p: np.ndarray, bins: int = 10) -> pd.DataFrame:
    q = pd.qcut(pd.Series(p).rank(method="first"), bins, labels=False)
    df = pd.DataFrame({"y": y, "p": p, "bin": q.to_numpy()})
    g = df.groupby("bin").agg(mean_pred=("p", "mean"), observed=("y", "mean"), n=("y", "size")).reset_index(drop=True)
    return g


def expected_calibration_error(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    r = reliability(y, p, bins)
    return float(np.sum(r["n"] * (r["mean_pred"] - r["observed"]).abs()) / r["n"].sum())


def cluster_bootstrap(
    df: pd.DataFrame, score_cols: dict[str, str], n_boot: int = 500, seed: int = 20261222, cluster: str = "suburb_key"
) -> dict[str, dict[str, tuple[float, float]]]:
    """Resample suburbs with replacement; return 95% percentile CIs for PR-AUC and Brier per score column
    and for the PR-AUC difference of every score versus the first one listed (the champion)."""
    rng = np.random.default_rng(seed)
    groups = {k: g.index.to_numpy() for k, g in df.groupby(cluster)}
    keys = np.array(list(groups))
    names = list(score_cols)
    draws: dict[str, list[float]] = {f"{n}|{m}": [] for n in names for m in ("pr_auc", "brier")}
    diffs: dict[str, list[float]] = {n: [] for n in names[1:]}
    y = df["y"].to_numpy()
    for _ in range(n_boot):
        idx = np.concatenate([groups[k] for k in rng.choice(keys, len(keys))])
        yy = y[idx]
        if yy.sum() == 0:
            continue
        pr = {}
        for n in names:
            p = df[score_cols[n]].to_numpy()[idx]
            pr[n] = average_precision_score(yy, p)
            draws[f"{n}|pr_auc"].append(pr[n])
            draws[f"{n}|brier"].append(brier_score_loss(yy, np.clip(p, 0, 1)))
        for n in names[1:]:
            diffs[n].append(pr[names[0]] - pr[n])
    ci = lambda v: (float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975)))  # noqa: E731
    out: dict[str, dict[str, tuple[float, float]]] = {
        n: {"pr_auc": ci(draws[f"{n}|pr_auc"]), "brier": ci(draws[f"{n}|brier"])} for n in names
    }
    for n in names[1:]:
        out[n]["pr_auc_gain_of_champion"] = ci(diffs[n])
    return out


def subgroup_table(df: pd.DataFrame, col: str, score: str) -> pd.DataFrame:
    rows = []
    for k, g in df.groupby(col):
        if g["y"].sum() < 5:
            continue
        rows.append({col: k, **metrics(g["y"].to_numpy(), g[score].to_numpy())})
    return pd.DataFrame(rows)
