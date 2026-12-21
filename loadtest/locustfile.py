"""Locust load test: `make loadtest` (service must be running on :8000)."""
import json
import random
from pathlib import Path

from locust import HttpUser, between, task

REF = json.loads(Path("data/load_instances.json").read_text())
KEYS = json.loads(Path("data/load_suburbs.json").read_text())


class Client(HttpUser):
    wait_time = between(0.01, 0.05)

    @task(6)
    def predict_batch(self) -> None:
        self.client.post("/predict", json={"instances": random.sample(REF, 20)}, name="/predict (20 rows)")

    @task(3)
    def suburb_score(self) -> None:
        self.client.get(f"/suburbs/{random.choice(KEYS)}/score", name="/suburbs/{key}/score")

    @task(1)
    def health(self) -> None:
        self.client.get("/health")
