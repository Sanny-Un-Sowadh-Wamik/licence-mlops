import json
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from licmlops.panel import FEATURES
from licmlops.serve import create_app
from tests.conftest import StubModel, feature_frame

INFO = {
    "name": "licence-open-next-month",
    "alias": "champion",
    "version": "7",
    "run_id": "abc",
    "data_sha256": "x",
    "git_commit": "y",
    "val_pr_auc": 0.38,
}


@pytest.fixture
def client(tmp_path: Path):
    latest = feature_frame(5).assign(suburb_key=[10, 11, 12, 13, 14], month="2026-11")
    fp = tmp_path / "latest.parquet"
    latest.to_parquet(fp)
    app = create_app(loader=lambda: (StubModel(), INFO), log_path=tmp_path / "log.jsonl", features_path=fp)
    with TestClient(app) as c:
        c.log = tmp_path / "log.jsonl"
        yield c


def payload(n=2):
    rows = feature_frame(n).round(4).to_dict(orient="records")
    return {"instances": [{k: (None if pd.isna(v) else v) for k, v in r.items()} for r in rows]}


def test_health_and_model_info(client):
    assert client.get("/health").json() == {"status": "ok", "model_version": "7"}
    m = client.get("/model").json()
    assert m["version"] == "7" and m["features"] == FEATURES and m["data_sha256"] == "x"


def test_predict_returns_probabilities_in_range_with_model_version(client):
    r = client.post("/predict", json=payload(3))
    assert r.status_code == 200
    body = r.json()
    assert len(body["probabilities"]) == 3 and all(0 <= p <= 1 for p in body["probabilities"])
    assert body["model_version"] == "7"


def test_optional_fields_may_be_null(client):
    p = payload(1)
    for f in ("d3", "d6", "d12", "nbr_new6", "log_pop"):
        p["instances"][0][f] = None
    assert client.post("/predict", json=p).status_code == 200


@pytest.mark.parametrize(
    "mutate",
    [
        lambda i: i.pop("n_total"),  # missing required field
        lambda i: i.update(n_total=-1),  # negative count
        lambda i: i.update(metro=2),  # out of range
        lambda i: i.update(moy_sin=1.5),  # out of range
        lambda i: i.update(unexpected_field=1),  # extra field forbidden
        lambda i: i.update(new12="lots"),  # wrong type
    ],
)
def test_invalid_payloads_are_rejected_with_422(client, mutate):
    p = payload(1)
    mutate(p["instances"][0])
    assert client.post("/predict", json=p).status_code == 422


def test_empty_and_oversized_batches_are_rejected(client):
    assert client.post("/predict", json={"instances": []}).status_code == 422
    big = {"instances": payload(1)["instances"] * 1001}
    assert client.post("/predict", json=big).status_code == 422


def test_suburb_score_uses_stored_features_and_404s_for_unknown(client):
    r = client.get("/suburbs/11/score")
    assert r.status_code == 200 and r.json()["feature_month"] == "2026-11" and 0 <= r.json()["probability"] <= 1
    assert client.get("/suburbs/999/score").status_code == 404


def test_requests_are_logged_without_personal_data(client):
    client.post("/predict", json=payload(2))
    client.get("/suburbs/10/score")
    lines = [json.loads(x) for x in client.log.read_text().splitlines()]
    assert {r["path"] for r in lines} == {"/predict", "/suburbs/10/score"}
    assert all(set(r) == {"ts", "path", "status", "ms", "model_version"} for r in lines)


def test_service_reports_503_until_model_loaded(tmp_path):
    app = create_app(
        loader=lambda: (None, {"version": "0"}), log_path=tmp_path / "l.jsonl", features_path=tmp_path / "none.parquet"
    )
    with TestClient(app) as c:
        assert c.get("/health").json()["status"] == "loading"
        assert c.post("/predict", json=payload(1)).status_code == 503
