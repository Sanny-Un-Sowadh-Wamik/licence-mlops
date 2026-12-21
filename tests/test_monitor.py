import numpy as np
import pandas as pd

from licmlops import monitor as M
from licmlops.panel import FEATURES


def test_psi_is_near_zero_for_same_distribution_and_large_for_a_shift():
    rng = np.random.default_rng(0)
    a, b = rng.normal(0, 1, 5000), rng.normal(0, 1, 5000)
    assert M.psi(a, b) < 0.02
    assert M.psi(a, rng.normal(1.5, 1, 5000)) > 0.5
    assert M.psi(a, a * 0 + np.nan) != M.psi(a, b)  # NaN share is its own bin


def test_ks_detects_shift():
    rng = np.random.default_rng(1)
    assert M.ks_p(rng.normal(0, 1, 2000), rng.normal(0.5, 1, 2000)) < 1e-6
    assert M.ks_p(rng.normal(0, 1, 2000), rng.normal(0, 1, 2000)) > 0.001


def synthetic_panel(seed=0, months=14):
    rng = np.random.default_rng(seed)
    rows = []
    for k in range(months):
        m = f"2025-{(k % 12) + 1:02d}" if k < 12 else f"2026-{k - 11:02d}"
        n = 400
        df = pd.DataFrame({f: rng.poisson(2, n).astype(float) for f in FEATURES})
        df["y"] = (rng.uniform(size=n) < 0.05 + 0.02 * (df["new12"] > 3)).astype(int)
        df["label_month"] = m
        rows.append(df)
    return pd.concat(rows, ignore_index=True)


SCORE = lambda df: (0.05 + 0.02 * (df["new12"] > 3)).to_numpy()  # noqa: E731


def test_replay_is_quiet_on_stable_data_and_alerts_on_a_planted_shift():
    p = synthetic_panel()
    months = sorted(p["label_month"].unique())
    ref = p[p["label_month"].isin(months[:8])]
    scope = p[p["label_month"].isin(months[8:])]
    quiet = M.replay(ref, scope, SCORE, FEATURES, FEATURES, months[9], val_brier=0.05)
    assert not quiet["retrain"].any()
    shifted = M.plant_shift(scope, months[-3:], factor=3.0)
    loud = M.replay(ref, shifted, SCORE, FEATURES, FEATURES, months[9], val_brier=0.05)
    assert loud["retrain"].any()
    assert loud["max_psi"].max() > M.PSI_ALERT > quiet["max_psi"].max()


def test_retrain_rule_needs_consecutive_months_not_one_blip():
    p = synthetic_panel(seed=3)
    months = sorted(p["label_month"].unique())
    ref, scope = p[p["label_month"].isin(months[:8])], p[p["label_month"].isin(months[8:])]
    blip = M.plant_shift(scope, [months[-1]], factor=4.0)  # one month only
    res = M.replay(ref, blip, SCORE, FEATURES, FEATURES, months[9], val_brier=0.05)
    assert res["features_in_alert"].iloc[-1] >= M.RETRAIN_MIN_FEATURES
    assert not res["retrain"].iloc[-1]


def test_performance_uses_only_months_whose_labels_are_known():
    p = synthetic_panel(seed=4)
    months = sorted(p["label_month"].unique())
    ref, scope = p[p["label_month"].isin(months[:8])], p[p["label_month"].isin(months[8:])]
    res = M.replay(ref, scope, SCORE, FEATURES, FEATURES, months[8], val_brier=0.05)
    assert np.isnan(res["rolling_brier"].iloc[0])  # first replay month has no earlier labelled month yet
