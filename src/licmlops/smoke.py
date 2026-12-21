"""CI smoke test: train, calibrate, log and register a tiny model on synthetic data in a temporary MLflow store."""

from __future__ import annotations

import tempfile
from pathlib import Path

import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient

from .model import CalibratedModel, PlattCalibrator
from .panel import FEATURES


def main() -> None:
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.poisson(2, (800, len(FEATURES))).astype(float), columns=FEATURES)
    y = (X["new12"] + rng.normal(0, 1, 800) > 3).astype(int)
    gbm = lgb.LGBMClassifier(n_estimators=30, verbose=-1, random_state=0).fit(X, y)
    cal = PlattCalibrator().fit(np.asarray(gbm.predict_proba(X))[:, 1], y.to_numpy())
    with tempfile.TemporaryDirectory() as d:
        mlflow.set_tracking_uri(f"sqlite:///{d}/m.db")
        exp = mlflow.create_experiment("smoke", artifact_location=Path(d, "a").as_uri())
        with mlflow.start_run(experiment_id=exp):
            info = mlflow.pyfunc.log_model(
                name="model",
                python_model=CalibratedModel(gbm, cal, FEATURES, {}),
                input_example=X.head(2),
                pip_requirements=["mlflow"],
            )
        mv = mlflow.register_model(info.model_uri, "smoke-model")
        MlflowClient().set_registered_model_alias("smoke-model", "champion", mv.version)
        p = mlflow.pyfunc.load_model("models:/smoke-model@champion").predict(X.head(5))
        assert len(p) == 5 and ((p >= 0) & (p <= 1)).all()
    print("smoke ok")


if __name__ == "__main__":
    main()
