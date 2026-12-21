import numpy as np
import pandas as pd
import pytest

from licmlops.panel import FEATURES


def feature_frame(n: int = 600, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({f: rng.poisson(2, n).astype(float) for f in FEATURES})
    df["metro"] = rng.integers(0, 2, n).astype(float)
    df["moy_sin"], df["moy_cos"] = np.sin(rng.uniform(0, 6.28, n)), np.cos(rng.uniform(0, 6.28, n))
    df["post_july"] = rng.integers(0, 2, n).astype(float)
    df["log_pop"] = rng.normal(11, 1, n)
    df["d12"] = rng.normal(0, 3, n)
    return df


@pytest.fixture
def frame() -> pd.DataFrame:
    return feature_frame()


class StubModel:
    """Stands in for the registry model in API tests: probability rises with recent openings."""

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return (1 / (1 + np.exp(-(df["new12"].to_numpy(float) - 4) / 2))).clip(0, 1)
