"""Month-by-month drift replay over the test period, real and planted; writes results/replay_*.csv and a figure."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import monitor as M  # noqa: E402
from . import panel as P  # noqa: E402
from .serve import load_champion  # noqa: E402
from .train import DATA, TRACKING  # noqa: E402


def main() -> dict:
    out = Path("results")
    panel = pd.read_parquet(DATA / "panel.parquet")
    metrics = json.loads((out / "metrics.json").read_text())
    sp = P.split_by_label_month(panel)
    ref = sp["train"][sp["train"]["d12"].notna()]  # warmed-up reference: full 12-month history available
    model, info = load_champion(TRACKING)
    score = lambda df: np.asarray(model.predict(df[P.FEATURES]), float)  # noqa: E731
    val_brier = metrics["metrics"]["val"]["lightgbm_calibrated"]["brier"]
    start = sp["test"]["label_month"].min()
    # replay uses validation + test months so the trailing windows are full
    scope = panel[panel["label_month"] >= sp["val"]["label_month"].min()]
    real = M.replay(ref, scope, score, P.FEATURES, P.MONITORED, start, val_brier)
    planted_months = sorted(sp["test"]["label_month"].unique())[3:]  # last three test months
    planted_panel = M.plant_shift(scope, planted_months, factor=2.0)
    planted = M.replay(ref, planted_panel, score, P.FEATURES, P.MONITORED, start, val_brier)
    real.to_csv(out / "replay_real.csv", index=False)
    planted.to_csv(out / "replay_planted.csv", index=False)
    # data-contract drift on the flag-based late-night count (not a model feature)
    allp = panel.copy()
    flag = []
    for m in sorted(allp["label_month"].unique()):
        cur = allp[allp["label_month"] == m]
        flag.append(
            {"label_month": m, "psi_late_flag": M.psi(ref["late_flag_n"].to_numpy(), cur["late_flag_n"].to_numpy())}
        )
    flag_df = pd.DataFrame(flag)
    tot = allp.groupby("label_month")["late_flag_n"].sum()
    flag_df["late_flag_total"] = flag_df["label_month"].map(tot).to_numpy()
    flag_df["total_change"] = flag_df["late_flag_total"].pct_change()
    flag_df.to_csv(out / "drift_late_flag.csv", index=False)

    fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
    for a, (d, title) in zip(
        ax[:2],
        ((real, "Real test months"), (planted, "Planted shift (x2 stock and openings, last 3 months)")),
        strict=True,
    ):
        a.plot(d["label_month"], d["max_psi"], "o-", color="#7a1f3d", label="max feature PSI")
        a.axhline(M.PSI_ALERT, color="#c2410c", ls="--", lw=1, label=f"alert {M.PSI_ALERT}")
        for m in d.loc[d["retrain"], "label_month"]:
            a.axvspan(m, m, color="#c2410c", alpha=0.25, lw=6)
        a.set_title(title, fontsize=9.5, fontweight="bold")
        a.tick_params(axis="x", rotation=45, labelsize=8)
        a.legend(frameon=False, fontsize=8)
        a.spines[["top", "right"]].set_visible(False)
    ax[2].plot(flag_df["label_month"], flag_df["psi_late_flag"], color="#0b63a8")
    ax[2].axhline(M.PSI_ALERT, color="#c2410c", ls="--", lw=1)
    ax[2].set_title("Flag-based late-night count vs training window (PSI)", fontsize=9.5, fontweight="bold")
    ax[2].set_xticks(ax[2].get_xticks()[::8])
    ax[2].tick_params(axis="x", rotation=45, labelsize=8)
    ax[2].spines[["top", "right"]].set_visible(False)
    Path("figures").mkdir(exist_ok=True)
    fig.savefig("figures/drift_replay.png", dpi=150, bbox_inches="tight")
    first_warn = flag_df.loc[flag_df["psi_late_flag"] > M.PSI_WARN, "label_month"].min()
    first_shift = flag_df.loc[flag_df["total_change"].abs() > M.LEVEL_SHIFT, "label_month"].min()
    res = {
        "model_version": info["version"],
        "real_retrain_months": real.loc[real["retrain"], "label_month"].tolist(),
        "planted_retrain_months": planted.loc[planted["retrain"], "label_month"].tolist(),
        "planted_months": planted_months,
        "late_flag_first_psi_warn_month": first_warn,
        "late_flag_first_level_shift_month": first_shift,
        "late_flag_max_psi": float(flag_df["psi_late_flag"].max()),
        "real_max_psi": float(real["max_psi"].max()),
        "planted_max_psi": float(planted["max_psi"].max()),
        "real_rolling_brier_last": float(real["rolling_brier"].dropna().iloc[-1]),
        "val_brier": val_brier,
    }
    (out / "drift_summary.json").write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    print(json.dumps(main(), indent=1))
