"""Feature rows for the latest observed month (no label yet): what the service scores."""

from __future__ import annotations

from pathlib import Path

from . import panel as P


def main(out: Path = Path("data/serving_features.parquet")) -> int:
    df = P.build_panel(include_unlabelled=True)
    latest = df[df["y"].isna()].drop(columns=["y"])
    latest.to_parquet(out, index=False)
    return len(latest)


if __name__ == "__main__":
    print(main(), "suburbs scored for", end=" ")
    import pandas as pd

    print(pd.read_parquet("data/serving_features.parquet")["month"].iloc[0])
