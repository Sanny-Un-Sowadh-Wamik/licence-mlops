"""Registry round trip against a temporary MLflow store: log -> register -> alias -> load -> predict."""

import lightgbm as lgb
import mlflow
import numpy as np
import pytest
from mlflow.tracking import MlflowClient

from licmlops import serve
from licmlops.model import CalibratedModel, PlattCalibrator
from licmlops.panel import FEATURES
from tests.conftest import feature_frame


@pytest.fixture
def store(tmp_path, monkeypatch):
    uri = f"sqlite:///{tmp_path}/mlflow.db"
    mlflow.set_tracking_uri(uri)
    exp = mlflow.create_experiment("t", artifact_location=(tmp_path / "art").as_uri())
    monkeypatch.setattr(serve, "MODEL_NAME", "test-model")
    return uri, exp


def register(exp, seed, alias=True):
    X = feature_frame(500, seed)
    y = (X["new12"] + np.random.default_rng(seed).normal(0, 1, len(X)) > 3).astype(int)
    gbm = lgb.LGBMClassifier(n_estimators=20, verbose=-1, random_state=seed).fit(X[FEATURES], y)
    cal = PlattCalibrator().fit(gbm.predict_proba(X[FEATURES])[:, 1], y.to_numpy())
    with mlflow.start_run(experiment_id=exp) as r:
        mlflow.set_tag("data_sha256", f"sha{seed}")
        info = mlflow.pyfunc.log_model(
            name="model",
            python_model=CalibratedModel(gbm, cal, FEATURES, {}),
            input_example=X[FEATURES].head(3),
            pip_requirements=["mlflow"],
        )
    mv = mlflow.register_model(info.model_uri, "test-model")
    if alias:
        MlflowClient().set_registered_model_alias("test-model", "champion", mv.version)
    return mv.version, r.info.run_id


def test_alias_drives_the_served_model_and_can_be_moved(store):
    uri, exp = store
    v1, _ = register(exp, 1)
    model, info = serve.load_champion(uri)
    assert info["version"] == str(v1) and info["data_sha256"] == "sha1"
    p = np.asarray(model.predict(feature_frame(50, 9)[FEATURES]))
    assert p.shape == (50,) and ((p >= 0) & (p <= 1)).all()
    v2, _ = register(exp, 2)  # new version, alias moved by register()
    _, info2 = serve.load_champion(uri)
    assert info2["version"] == str(v2) and info2["data_sha256"] == "sha2" and v2 != v1


def test_platt_calibrator_is_monotonic_and_keeps_ranking():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.01, 0.9, 2000)
    y = (rng.uniform(size=2000) < p * 0.5).astype(int)
    cal = PlattCalibrator().fit(p, y)
    grid = np.linspace(0.01, 0.9, 50)
    out = cal.predict(grid)
    assert (np.diff(out) >= 0).all()
