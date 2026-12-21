"""Train, evaluate, track and register. Run: `python -m licmlops.train` (see `make train`)."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import lightgbm as lgb  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from mlflow.models import infer_signature  # noqa: E402
from mlflow.tracking import MlflowClient  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from . import evaluate as EV  # noqa: E402
from . import panel as P  # noqa: E402
from .model import CalibratedModel, PlattCalibrator  # noqa: E402

SEED = 20261222
MODEL_NAME = "licence-open-next-month"
DATA = Path("data")
TRACKING = os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{DATA.resolve()}/mlflow.db")
ARTIFACTS = DATA.resolve() / "mlartifacts"
F = P.FEATURES
WINE, BLUE, ORANGE, GREEN, GREY = "#7a1f3d", "#0b63a8", "#c2410c", "#00875a", "#8a8a8a"


def git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except Exception:
        return "unknown"


def baselines(df: pd.DataFrame, full: pd.DataFrame) -> dict[str, np.ndarray]:
    """Scores for the baseline models, computed from the panel without fitting on the evaluation rows."""
    # 1) same calendar month last year: openings in that suburb in label_month - 12 months
    key = full.set_index(["suburb_key", "label_month"])["y"]
    ly = np.array(
        [key.get((s, P.month_add(m, -12)), np.nan) for s, m in zip(df["suburb_key"], df["label_month"], strict=True)],
        float,
    )
    # 2) rolling 12-month opening rate
    rate = df["new12"].to_numpy(float) / 12.0
    return {"same_month_last_year": np.nan_to_num(ly, nan=0.0), "rolling_12m_rate": rate}


def reliability_plot(tests: dict[str, tuple[np.ndarray, np.ndarray]], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.plot([0, 0.3], [0, 0.3], color=GREY, ls="--", lw=1)
    for (name, (y, p)), c in zip(tests.items(), (ORANGE, WINE), strict=False):
        r = EV.reliability(y, p)
        ax.plot(r["mean_pred"], r["observed"], "o-", color=c, label=name, ms=4)
    ax.set_xlabel("mean predicted probability")
    ax.set_ylabel("observed frequency")
    ax.set_title("Reliability on the test months")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlim(0, 0.3)
    ax.set_ylim(0, 0.3)
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def importance_plot(imp: pd.Series, path: Path) -> None:
    top = imp.sort_values().tail(12)
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    ax.barh(list(top.index), top.to_numpy(), color=WINE)
    ax.set_xlabel("mean |SHAP value| (log-odds), test months")
    ax.set_title("What drives the predictions (associations, not causes)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def pr_plot(tests: dict[str, tuple[np.ndarray, np.ndarray]], path: Path) -> None:
    from sklearn.metrics import precision_recall_curve

    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    for (name, (y, p)), c in zip(tests.items(), (GREY, BLUE, GREEN, WINE), strict=False):
        pr, rc, _ = precision_recall_curve(y, p)
        ax.plot(rc, pr, color=c, label=name, lw=1.8)
    ax.axhline(next(iter(tests.values()))[0].mean(), color="#bbb", ls=":", lw=1)
    ax.set_xlabel("recall")
    ax.set_ylabel("precision")
    ax.set_title("Precision-recall on the test months")
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run(
    panel_path: Path = DATA / "panel.parquet", out: Path = Path("results"), register: bool = True, n_boot: int = 500
) -> dict:
    out.mkdir(exist_ok=True)
    panel = pd.read_parquet(panel_path) if panel_path.exists() else P.build_panel()
    if not panel_path.exists():
        panel.to_parquet(panel_path)
    sha = P.sha256_frame(panel)
    sp = P.split_by_label_month(panel)
    tr, va, te = sp["train"].reset_index(drop=True), sp["val"].reset_index(drop=True), sp["test"].reset_index(drop=True)
    results: dict = {
        "data_sha256": sha,
        "rows": {k: len(v) for k, v in sp.items()},
        "label_months": {k: [v["label_month"].min(), v["label_month"].max()] for k, v in sp.items()},
        "prevalence": {k: float(v["y"].mean()) for k, v in sp.items()},
    }

    scores: dict[str, dict[str, np.ndarray]] = {"val": {}, "test": {}}
    for split, df in (("val", va), ("test", te)):
        for k, v in baselines(df, panel).items():
            scores[split][k] = v
    # logistic regression
    lr = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.3, max_iter=2000))
    lr.fit(tr[F], tr["y"])
    for split, df in (("val", va), ("test", te)):
        scores[split]["logistic_regression"] = np.asarray(lr.predict_proba(df[F]))[:, 1]
    # random forest
    rf = make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestClassifier(
            n_estimators=300, min_samples_leaf=25, max_features="sqrt", n_jobs=-1, random_state=SEED
        ),
    )
    rf.fit(tr[F], tr["y"])
    for split, df in (("val", va), ("test", te)):
        scores[split]["random_forest"] = np.asarray(rf.predict_proba(df[F]))[:, 1]
    # LightGBM with early stopping on validation log loss
    params: dict[str, Any] = dict(
        n_estimators=600,
        learning_rate=0.03,
        num_leaves=15,
        min_child_samples=80,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=5.0,
        random_state=SEED,
        verbose=-1,
    )
    gbm = lgb.LGBMClassifier(**params)
    gbm.fit(
        tr[F],
        tr["y"],
        eval_set=[(va[F], va["y"])],
        eval_metric="binary_logloss",
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    raw_val = np.asarray(gbm.predict_proba(va[F]))[:, 1]
    iso = PlattCalibrator().fit(raw_val, va["y"].to_numpy())
    for split, df in (("val", va), ("test", te)):
        raw = np.asarray(gbm.predict_proba(df[F]))[:, 1]
        scores[split]["lightgbm_raw"] = raw
        scores[split]["lightgbm_calibrated"] = np.clip(iso.predict(raw), 0, 1)

    results["metrics"] = {
        split: {name: EV.metrics(df["y"].to_numpy(), scores[split][name]) for name in scores[split]}
        for split, df in (("val", va), ("test", te))
    }
    results["ece_test"] = {
        name: EV.expected_calibration_error(te["y"].to_numpy(), p)
        for name, p in scores["test"].items()
        if name not in ("same_month_last_year", "rolling_12m_rate")
    }
    results["best_iteration"] = int(gbm.best_iteration_ or params["n_estimators"])

    # bootstrap CIs (test) clustered by suburb
    tt = te.copy()
    for name, p in scores["test"].items():
        tt[f"s_{name}"] = p
    cols = {
        "lightgbm_calibrated": "s_lightgbm_calibrated",
        "rolling_12m_rate": "s_rolling_12m_rate",
        "logistic_regression": "s_logistic_regression",
        "random_forest": "s_random_forest",
    }
    results["bootstrap_ci_test"] = EV.cluster_bootstrap(tt, cols, n_boot=n_boot, seed=SEED)
    # subgroups
    tt["area"] = np.where(tt["metro"] == 1, "Metro", "Regional")
    results["subgroups_test"] = EV.subgroup_table(tt, "area", "s_lightgbm_calibrated").to_dict(orient="records")
    # SHAP via native TreeSHAP
    contrib = np.asarray(gbm.booster_.predict(te[F], pred_contrib=True))[:, :-1]
    imp = pd.Series(np.abs(contrib).mean(axis=0), index=F).sort_values(ascending=False)
    results["shap_top"] = {k: float(v) for k, v in imp.head(10).items()}
    results["shap_note"] = "Mean absolute TreeSHAP contributions; associations in the data, not causes."

    figs = Path("figures")
    reliability_plot(
        {
            "LightGBM (uncalibrated)": (te["y"].to_numpy(), scores["test"]["lightgbm_raw"]),
            "LightGBM (calibrated)": (te["y"].to_numpy(), scores["test"]["lightgbm_calibrated"]),
        },
        figs / "reliability.png",
    )
    importance_plot(imp, figs / "shap.png")
    pr_plot(
        {
            "rolling 12m rate": (te["y"].to_numpy(), scores["test"]["rolling_12m_rate"]),
            "logistic regression": (te["y"].to_numpy(), scores["test"]["logistic_regression"]),
            "random forest": (te["y"].to_numpy(), scores["test"]["random_forest"]),
            "LightGBM calibrated": (te["y"].to_numpy(), scores["test"]["lightgbm_calibrated"]),
        },
        figs / "pr_curve.png",
    )

    # reference statistics for drift monitoring (training window)
    ref = tr[F + P.MONITOR_ONLY]
    ref.describe().T.to_csv(out / "reference_stats.csv")
    ref.sample(min(len(ref), 20000), random_state=SEED).to_parquet(DATA / "reference_sample.parquet")

    # MLflow tracking and registry
    mlflow.set_tracking_uri(TRACKING)
    exp = mlflow.get_experiment_by_name("licence-open-next-month")
    exp_id = (
        exp.experiment_id
        if exp
        else mlflow.create_experiment("licence-open-next-month", artifact_location=ARTIFACTS.as_uri())
    )
    run_id = None
    with mlflow.start_run(experiment_id=exp_id, run_name="lightgbm-calibrated") as r:
        run_id = r.info.run_id
        mlflow.log_params({**{k: v for k, v in params.items() if k != "verbose"}, "features": len(F), "seed": SEED})
        mlflow.set_tags({"data_sha256": sha, "git_commit": git_commit(), "label": "new licence in suburb in month t+1"})
        for split in ("val", "test"):
            for name in ("lightgbm_calibrated", "logistic_regression", "rolling_12m_rate"):
                for k, v in results["metrics"][split][name].items():
                    if k in ("pr_auc", "brier", "roc_auc", "log_loss"):
                        mlflow.log_metric(f"{split}_{name}_{k}", v)
        for f in figs.glob("*.png"):
            mlflow.log_artifact(str(f), "figures")
        mlflow.log_dict(results["metrics"], "metrics.json")
        wrapper = CalibratedModel(
            gbm,
            iso,
            F,
            {"data_sha256": sha, "git_commit": git_commit(), "trained_label_months": results["label_months"]},
        )
        example = te[F].head(5)
        sig = infer_signature(example, wrapper.predict_proba(example))
        info = mlflow.pyfunc.log_model(
            name="model",
            python_model=wrapper,
            signature=sig,
            input_example=example,
            code_paths=[str(Path(__file__).parent)],
            pip_requirements=["mlflow", "lightgbm", "scikit-learn", "pandas", "numpy"],
        )
        results["mlflow"] = {"run_id": run_id, "model_uri": info.model_uri}
        if register:
            client = MlflowClient()
            mv = mlflow.register_model(info.model_uri, MODEL_NAME)
            champion_val = None
            try:
                cur = client.get_model_version_by_alias(MODEL_NAME, "champion")
                assert cur.run_id is not None
                champion_val = client.get_run(cur.run_id).data.metrics.get("val_lightgbm_calibrated_pr_auc")
            except Exception:
                pass
            new_val = results["metrics"]["val"]["lightgbm_calibrated"]["pr_auc"]
            promoted = champion_val is None or new_val >= champion_val
            if promoted:
                client.set_registered_model_alias(MODEL_NAME, "champion", mv.version)
            results["registry"] = {
                "version": mv.version,
                "promoted_to_champion": bool(promoted),
                "val_pr_auc": new_val,
                "previous_champion_val_pr_auc": champion_val,
            }
    (out / "metrics.json").write_text(json.dumps(results, indent=1, default=float))
    return results


if __name__ == "__main__":
    r = run()
    t = r["metrics"]["test"]
    print({k: round(v["pr_auc"], 4) for k, v in t.items()}, "prevalence", round(r["prevalence"]["test"], 4))
    print({k: round(v["brier"], 4) for k, v in t.items()})
    print(r["registry"])
