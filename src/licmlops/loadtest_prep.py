"""Write the request payloads the load test samples from (real feature rows from the reference sample)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .panel import FEATURES


def main() -> None:
    ref = (
        pd.read_parquet("data/reference_sample.parquet")[FEATURES]
        .dropna(subset=["d12", "log_pop", "nbr_new6"])
        .head(400)
    )
    Path("data/load_instances.json").write_text(json.dumps(ref.round(6).to_dict(orient="records")))
    keys = pd.read_parquet("data/serving_features.parquet")["suburb_key"].tolist()
    Path("data/load_suburbs.json").write_text(json.dumps([int(k) for k in keys]))
    print(len(ref), "instances,", len(keys), "suburbs")


if __name__ == "__main__":
    main()
