import numpy as np
import pandas as pd

from licmlops import evaluate as EV


def test_metrics_are_sane_and_bootstrap_is_reproducible():
    rng = np.random.default_rng(0)
    n = 3000
    df = pd.DataFrame({"suburb_key": rng.integers(0, 300, n)})
    s = rng.uniform(size=n)
    df["y"] = (rng.uniform(size=n) < 0.05 + 0.3 * s * (s > 0.7)).astype(int)
    df["good"], df["bad"] = s, rng.uniform(size=n)
    m = EV.metrics(df["y"].to_numpy(), df["good"].to_numpy() * 0.3)
    assert 0 < m["pr_auc"] <= 1 and m["roc_auc"] > 0.5
    a = EV.cluster_bootstrap(df, {"good": "good", "bad": "bad"}, n_boot=60, seed=1)
    b = EV.cluster_bootstrap(df, {"good": "good", "bad": "bad"}, n_boot=60, seed=1)
    assert a == b
    lo, hi = a["bad"]["pr_auc_gain_of_champion"]
    assert hi > 0  # a model on the signal beats noise in at least the upper bound


def test_calibration_error_is_zero_for_perfectly_calibrated_bins():
    p = np.repeat([0.1, 0.5], 1000)
    y = np.concatenate([np.r_[np.ones(100), np.zeros(900)], np.r_[np.ones(500), np.zeros(500)]])
    assert EV.expected_calibration_error(y, p, bins=2) < 1e-9
