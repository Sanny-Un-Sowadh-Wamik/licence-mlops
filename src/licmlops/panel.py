"""Suburb-month panel from the P01 gold Parquet. Every feature at month t uses only information from months <= t."""

from __future__ import annotations

import hashlib
import os
import warnings
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

GOLD = Path(os.environ.get("P01_GOLD_DIR", Path.home() / "dev/portfolio/p01-liquor-lakehouse/data/gold"))
ERP = Path(os.environ.get("ERP_CSV", Path.home() / "dev/portfolio/p02-licence-dashboard/data/erp_lga.csv"))
WAVE_LABEL_MONTHS = ("2022-08",)  # the 2022-08 opening wave (publisher anomaly); labels of that month are excluded
GROUPS = [
    "Club",
    "Hospitality",
    "Late night",
    "Limited / permit",
    "Packaged liquor",
    "Producer / pre-retail",
    "Remote seller",
]
FEATURES = [f"n_{i}" for i in range(len(GROUPS))] + [
    "n_total",
    "n_late_cat",
    "capacity_k",
    "d3",
    "d6",
    "d12",
    "new3",
    "new6",
    "new12",
    "left3",
    "left6",
    "left12",
    "council_new6",
    "council_new12",
    "council_n",
    "nbr_new6",
    "metro",
    "log_pop",
    "moy_sin",
    "moy_cos",
    "post_july",
]
CALENDAR = ["moy_sin", "moy_cos", "post_july"]  # deterministic, so excluded from drift tests
MONITORED = [f for f in FEATURES if f not in CALENDAR and f not in ("metro", "log_pop")]
MONITOR_ONLY = ["late_flag_n"]  # flag-based late-night count: breaks at 2026-04; monitored, not a model feature


def month_add(m: str, k: int) -> str:
    y, mm = int(m[:4]), int(m[5:])
    t = y * 12 + (mm - 1) + k
    return f"{t // 12:04d}-{t % 12 + 1:02d}"


def months_between(a: str, b: str) -> list[str]:
    out, m = [], a
    while m <= b:
        out.append(m)
        m = month_add(m, 1)
    return out


def sha256_frame(df: pd.DataFrame) -> str:
    h = hashlib.sha256(pd.util.hash_pandas_object(df, index=False).to_numpy().tobytes())
    h.update(",".join(df.columns).encode())
    return h.hexdigest()


def load_raw(gold: Path = GOLD) -> dict[str, pd.DataFrame]:
    con = duckdb.connect()
    for t in ("dim_licence", "dim_category", "dim_date", "fact_licence_snapshot", "fact_licence_event"):
        con.sql(f"create view {t} as select * from '{gold}/{t}.parquet'")
    obs = (
        con.sql("select strftime(snapshot_month,'%Y-%m') m from dim_date where is_snapshot_available order by 1")
        .df()["m"]
        .tolist()
    )
    stock = con.sql("""
        select d.suburb_key, strftime(f.snapshot_month,'%Y-%m') m, c.category_group grp,
               count(*) n, coalesce(sum(f.max_capacity),0) cap,
               count(*) filter (where c.is_late_night_licence) late_cat,
               count(*) filter (where f.trades_after_11pm) late_flag
        from fact_licence_snapshot f join dim_licence d using (licence_key) join dim_category c on c.category_key = d.category_key
        group by all""").df()
    events = con.sql("""
        select d.suburb_key, strftime(e.event_month,'%Y-%m') m, e.event_type, e.left_censored, e.is_reopen, e.is_reissue_wave, e.in_event_wave
        from fact_licence_event e asof join dim_licence d on e.licence_num = d.licence_num and e.event_month >= d.valid_from
        where e.event_type in ('opened','closed')""").df()
    sub = con.sql("""
        select d.suburb_key, any_value(d.council) council, mode(d.metro_regional) metro, avg(d.latitude) lat, avg(d.longitude) lon
        from dim_licence d group by 1""").df()
    return {"obs": pd.DataFrame({"m": obs}), "stock": stock, "events": events, "sub": sub}


def council_pop(councils: pd.Series, erp_csv: Path = ERP) -> pd.Series:
    if not erp_csv.exists():
        return pd.Series(np.nan, index=councils.index)
    import re

    def key(n: str) -> str:
        k = re.sub(r"\(.*?\)", "", n.casefold().replace("-", " ")).strip()
        for s in (
            " rural city council",
            " city council",
            " shire council",
            " borough council",
            " council",
            " rural city",
            " city",
            " shire",
            " borough",
        ):
            if k.endswith(s):
                k = k[: -len(s)]
                break
        return re.sub(r"\s+", " ", k).strip()

    table = pd.read_csv(erp_csv)
    table = table[table["year"] == 2025]
    by_key = pd.Series(table["erp"].to_numpy(), index=[key(n) for n in table["lga_name"]])
    return councils.fillna("").map(key).map(by_key)


def build_panel(
    raw: dict[str, pd.DataFrame] | None = None, with_erp: bool = True, include_unlabelled: bool = False
) -> pd.DataFrame:
    """One row per (suburb, observed month t) with label y = new licence in month t+1."""
    raw = raw or load_raw()
    obs = raw["obs"]["m"].tolist()
    cal = months_between(obs[0], obs[-1])
    cidx = {m: i for i, m in enumerate(cal)}
    sub = raw["sub"].set_index("suburb_key")
    keys = sorted(raw["stock"]["suburb_key"].unique())
    S, T = len(keys), len(cal)
    kpos = {k: i for i, k in enumerate(keys)}
    G = len(GROUPS)
    grp_idx = {g: i for i, g in enumerate(GROUPS)}

    n = np.full((T, S, G), np.nan)  # NaN = month not observed
    cap = np.full((T, S), np.nan)
    late_cat = np.full((T, S), np.nan)
    late_flag = np.full((T, S), np.nan)
    for m in obs:
        n[cidx[m]], cap[cidx[m]], late_cat[cidx[m]], late_flag[cidx[m]] = 0.0, 0.0, 0.0, 0.0
    st = raw["stock"]
    ti, si, gi = st["m"].map(cidx).to_numpy(), st["suburb_key"].map(kpos).to_numpy(), st["grp"].map(grp_idx).to_numpy()
    n[ti, si, gi] = st["n"].to_numpy()
    np.add.at(cap, (ti, si), st["cap"].to_numpy())
    np.add.at(late_cat, (ti, si), st["late_cat"].to_numpy())
    np.add.at(late_flag, (ti, si), st["late_flag"].to_numpy())
    total = np.nansum(n, axis=2)
    total[np.isnan(n[:, :, 0])] = np.nan

    ev = raw["events"]
    new = np.zeros((T, S))
    left = np.zeros((T, S))
    wave_open = np.zeros(T, dtype=bool)
    e_new = ev[(ev.event_type == "opened") & ~ev.left_censored & ~ev.is_reopen & ~ev.is_reissue_wave]
    e_left = ev[(ev.event_type == "closed") & ~ev.is_reissue_wave]
    np.add.at(new, (e_new["m"].map(cidx).to_numpy(), e_new["suburb_key"].map(kpos).to_numpy()), 1)
    np.add.at(left, (e_left["m"].map(cidx).to_numpy(), e_left["suburb_key"].map(kpos).to_numpy()), 1)
    for m in WAVE_LABEL_MONTHS:
        wave_open[cidx[m]] = True

    def last_obs_total(t: int, k: int) -> np.ndarray:
        """Stock at the last observed month at or before calendar month index t-k (NaN if none)."""
        j = t - k
        while j >= 0 and np.isnan(total[j, 0]):
            j -= 1
        return total[j] if j >= 0 else np.full(S, np.nan)

    def wsum(a: np.ndarray, t: int, w: int) -> np.ndarray:
        return a[max(0, t - w + 1) : t + 1].sum(axis=0)

    # suburb geometry for nearest-neighbour features (static; uses current coordinates of licences)
    lat = sub["lat"].reindex(keys).to_numpy(float)
    lon = sub["lon"].reindex(keys).to_numpy(float)
    ok = ~np.isnan(lat)
    nbr = np.full((S, 5), -1)
    if ok.sum() > 6:
        idx = np.where(ok)[0]
        dlat = lat[idx][:, None] - lat[idx][None, :]
        dlon = (lon[idx][:, None] - lon[idx][None, :]) * np.cos(np.radians(-37.8))
        dist = np.sqrt(dlat**2 + dlon**2)
        np.fill_diagonal(dist, np.inf)
        order = np.argsort(dist, axis=1)[:, :5]
        nbr[idx] = idx[order]
    councils = sub["council"].reindex(keys).fillna("NA").to_numpy()
    cid = pd.factorize(councils)[0]
    metro = (sub["metro"].reindex(keys).to_numpy() == "Metro").astype(float)
    pop = council_pop(pd.Series(councils)) if with_erp else pd.Series(np.nan, index=range(S))

    rows = []
    for m in obs[:-1] + ([obs[-1]] if include_unlabelled else []):
        t = cidx[m]
        last = t + 1 >= T
        if not last and np.isnan(total[t + 1, 0]):
            continue  # next month must be an observed snapshot
        if last and not include_unlabelled:
            continue
        if not last and cal[t + 1] in WAVE_LABEL_MONTHS:
            continue
        active = np.nan_to_num(total[t]) > 0
        if not active.any():
            continue
        feat = {"suburb_key": np.array(keys), "month": np.full(S, m)}
        for i in range(G):
            feat[f"n_{i}"] = n[t, :, i]
        feat["n_total"] = total[t]
        feat["n_late_cat"] = late_cat[t]
        feat["capacity_k"] = cap[t] / 1000.0
        for k in (3, 6, 12):
            feat[f"d{k}"] = total[t] - last_obs_total(t, k)
            feat[f"new{k}"] = wsum(new, t, k)
            feat[f"left{k}"] = wsum(left, t, k)
        c6, c12 = wsum(new, t, 6), wsum(new, t, 12)
        csum6 = pd.Series(c6).groupby(cid).transform("sum").to_numpy() - c6
        csum12 = pd.Series(c12).groupby(cid).transform("sum").to_numpy() - c12
        feat["council_new6"], feat["council_new12"] = csum6, csum12
        feat["council_n"] = pd.Series(np.nan_to_num(total[t])).groupby(cid).transform("sum").to_numpy()
        nb = np.where(nbr >= 0, c6[np.clip(nbr, 0, S - 1)], np.nan)
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            feat["nbr_new6"] = np.nanmean(nb, axis=1)
        feat["metro"], feat["log_pop"] = metro, np.log(pop.to_numpy(float))
        mo = int(m[5:])
        feat["moy_sin"], feat["moy_cos"] = (
            np.full(S, np.sin(2 * np.pi * mo / 12)),
            np.full(S, np.cos(2 * np.pi * mo / 12)),
        )
        feat["post_july"] = np.full(S, float(mo in (7, 8)))
        feat["late_flag_n"] = late_flag[t]
        feat["y"] = np.full(S, np.nan) if last else (new[t + 1] >= 1).astype(float)
        feat["label_month"] = np.full(S, month_add(cal[t], 1))
        df = pd.DataFrame(feat)
        rows.append(df[active])
    panel = pd.concat(rows, ignore_index=True)
    return panel


def split_by_label_month(panel: pd.DataFrame, n_val: int = 6, n_test: int = 6) -> dict[str, pd.DataFrame]:
    months = sorted(panel["label_month"].unique())
    test_m, val_m = months[-n_test:], months[-(n_test + n_val) : -n_test]
    train_m = months[: -(n_test + n_val)]
    return {
        "train": panel[panel["label_month"].isin(train_m)],
        "val": panel[panel["label_month"].isin(val_m)],
        "test": panel[panel["label_month"].isin(test_m)],
    }
