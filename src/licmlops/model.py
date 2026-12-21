"""Model wrapper that is logged to MLflow and served: LightGBM booster + Platt calibrator + feature contract."""

from __future__ import annotations

import numpy as np
import pandas as pd
from mlflow.pyfunc import PythonModel


class PlattCalibrator:
    """Sigmoid (Platt) scaling on the logit of the raw score. Monotonic and smooth, so it keeps the ranking (PR-AUC unchanged)."""

    def fit(self, p: np.ndarray, y: np.ndarray) -> PlattCalibrator:
        from sklearn.linear_model import LogisticRegression

        z = self._logit(p).reshape(-1, 1)
        self.lr = LogisticRegression(alpha=1e-6, max_iter=1000).fit(z, y)
        return self

    @staticmethod
    def _logit(p: np.ndarray) -> np.ndarray:
        p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))

    def predict(self, p: np.ndarray) -> np.ndarray:
        return self.lr.predict_proba(self._logit(p).reshape(-1, 1))[:, 1]


class CalibratedModel(PythonModel):
    """predict() returns calibrated probabilities of a new licence next month."""

    def __init__(self, model, calibrator, features: list[str], version_info: dict):
        self.model = model
        self.calibrator = calibrator
        self.features = features
        self.version_info = version_info

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        raw = self.model.predict_proba(X[self.features])[:, 1]
        return np.clip(self.calibrator.predict(raw), 0.0, 1.0)

    def predict(self, context, model_input: pd.DataFrame, params=None) -> np.ndarray:  # noqa: ARG002
        return self.predict_proba(model_input)
