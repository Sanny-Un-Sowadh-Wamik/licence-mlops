"""FastAPI service. The model is loaded from the MLflow registry by alias (default: champion)."""

from __future__ import annotations

import json
import math
import os
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from mlflow.tracking import MlflowClient
from pydantic import BaseModel, Field, field_validator

from .panel import FEATURES

MODEL_NAME = os.environ.get("MODEL_NAME", "licence-open-next-month")
ALIAS = os.environ.get("MODEL_ALIAS", "champion")
OPTIONAL = {
    "d3",
    "d6",
    "d12",
    "nbr_new6",
    "log_pop",
}  # NaN-able by construction (short history, unknown council)
BOUNDED = {"moy_sin": (-1, 1), "moy_cos": (-1, 1), "metro": (0, 1), "post_july": (0, 1)}


class Instance(BaseModel):
    """One suburb-month feature row. Counts must be non-negative; optional fields may be null."""

    model_config = {"extra": "forbid"}
    n_0: float = Field(ge=0)
    n_1: float = Field(ge=0)
    n_2: float = Field(ge=0)
    n_3: float = Field(ge=0)
    n_4: float = Field(ge=0)
    n_5: float = Field(ge=0)
    n_6: float = Field(ge=0)
    n_total: float = Field(ge=0)
    n_late_cat: float = Field(ge=0)
    capacity_k: float = Field(ge=0)
    d3: float | None = None
    d6: float | None = None
    d12: float | None = None
    new3: float = Field(ge=0)
    new6: float = Field(ge=0)
    new12: float = Field(ge=0)
    left3: float = Field(ge=0)
    left6: float = Field(ge=0)
    left12: float = Field(ge=0)
    council_new6: float = Field(ge=0)
    council_new12: float = Field(ge=0)
    council_n: float = Field(ge=0)
    nbr_new6: float | None = None
    metro: float = Field(ge=0, le=1)
    log_pop: float | None = None
    moy_sin: float = Field(ge=-1, le=1)
    moy_cos: float = Field(ge=-1, le=1)
    post_july: float = Field(ge=0, le=1)

    @field_validator("*", mode="before")
    @classmethod
    def no_nan_strings(cls, v: Any) -> Any:
        if isinstance(v, float) and math.isnan(v):
            return None
        return v


class PredictRequest(BaseModel):
    instances: list[Instance] = Field(min_length=1, max_length=1000)


class PredictResponse(BaseModel):
    probabilities: list[float]
    model_name: str
    model_version: str


def load_champion(tracking_uri: str | None = None) -> tuple[Any, dict]:
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient()
    mv = client.get_model_version_by_alias(MODEL_NAME, ALIAS)
    model = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}@{ALIAS}")
    assert mv.run_id is not None
    run = client.get_run(mv.run_id)
    info = {
        "name": MODEL_NAME,
        "alias": ALIAS,
        "version": str(mv.version),
        "run_id": mv.run_id,
        "data_sha256": run.data.tags.get("data_sha256"),
        "git_commit": run.data.tags.get("git_commit"),
        "val_pr_auc": run.data.metrics.get("val_lightgbm_calibrated_pr_auc"),
    }
    return model, info


def create_app(
    loader: Callable[[], tuple[Any, dict]] | None = None,
    log_path: Path | None = None,
    features_path: Path | None = None,
) -> FastAPI:
    state: dict[str, Any] = {"model": None, "info": None, "latest": None}
    log_file = log_path or Path(os.environ.get("PREDICTION_LOG", "data/prediction_log.jsonl"))

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        model, info = (loader or (lambda: load_champion(os.environ.get("MLFLOW_TRACKING_URI"))))()
        state["model"], state["info"] = model, info
        fp = features_path or Path(os.environ.get("SERVING_FEATURES", "data/serving_features.parquet"))
        if fp.exists():
            state["latest"] = pd.read_parquet(fp).set_index("suburb_key")
        yield

    app = FastAPI(
        title="Licence opening risk",
        version="0.1.0",
        description="Probability that a suburb gets at least one new liquor licence next month. Descriptive model; not for decisions about individual businesses.",
        lifespan=lifespan,
    )

    def score(df: pd.DataFrame) -> np.ndarray:
        return np.asarray(state["model"].predict(df[FEATURES]), float)

    @app.middleware("http")
    async def audit(request: Request, call_next):
        t0 = time.perf_counter()
        response = await call_next(request)
        if request.url.path.startswith("/predict") or request.url.path.startswith("/suburbs"):
            rec = {
                "ts": datetime.now(UTC).isoformat(timespec="seconds"),
                "path": request.url.path,
                "status": response.status_code,
                "ms": round((time.perf_counter() - t0) * 1000, 2),
                "model_version": (state["info"] or {}).get("version"),
            }
            try:
                log_file.parent.mkdir(parents=True, exist_ok=True)
                with log_file.open("a", encoding="utf8") as f:
                    f.write(json.dumps(rec) + "\n")
            except OSError:
                pass
        return response

    @app.get("/health")
    def health() -> dict:
        ok = state["model"] is not None
        return {"status": "ok" if ok else "loading", "model_version": (state["info"] or {}).get("version")}

    @app.get("/model")
    def model_info() -> dict:
        if state["info"] is None:
            raise HTTPException(503, "model not loaded")
        return {**state["info"], "features": FEATURES}

    @app.post("/predict", response_model=PredictResponse)
    def predict(req: PredictRequest) -> PredictResponse:
        if state["model"] is None:
            raise HTTPException(503, "model not loaded")
        df = pd.DataFrame([i.model_dump() for i in req.instances]).astype(float)
        p = score(df)
        return PredictResponse(
            probabilities=[round(float(x), 6) for x in p], model_name=MODEL_NAME, model_version=state["info"]["version"]
        )

    @app.get("/suburbs/{suburb_key}/score")
    def suburb_score(suburb_key: int) -> dict:
        if state["model"] is None:
            raise HTTPException(503, "model not loaded")
        latest = state["latest"]
        if latest is None or suburb_key not in latest.index:
            raise HTTPException(404, f"no features for suburb {suburb_key}")
        row = latest.loc[[suburb_key]].reset_index()
        return {
            "suburb_key": suburb_key,
            "feature_month": str(row["month"].iloc[0]),
            "probability": round(float(score(row)[0]), 6),
            "model_version": state["info"]["version"],
        }

    return app


app = create_app()  # `uvicorn licmlops.serve:app`
