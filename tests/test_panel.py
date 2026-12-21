"""Label definition, leakage and split tests on a small synthetic register."""

import numpy as np
import pandas as pd
import pytest

from licmlops import panel as P

OBS = [m for m in P.months_between("2022-01", "2023-06") if m != "2022-05"]  # 2022-05 has no file


def raw(extra_events=None, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for m in OBS:
        for s in (1, 2, 3):
            for g in ("Hospitality", "Club"):
                rows.append(
                    {
                        "suburb_key": s,
                        "m": m,
                        "grp": g,
                        "n": int(rng.integers(1, 6)),
                        "cap": 100,
                        "late_cat": 0,
                        "late_flag": 1,
                    }
                )
    ev = [  # suburb, month, type
        (1, "2022-03", "opened"),
        (1, "2022-08", "opened"),
        (2, "2022-09", "opened"),
        (1, "2022-10", "closed"),
        (3, "2022-06", "opened"),  # 2022-06 follows the missing 2022-05
    ] + (extra_events or [])
    events = pd.DataFrame(
        [
            {
                "suburb_key": s,
                "m": m,
                "event_type": t,
                "left_censored": False,
                "is_reopen": False,
                "is_reissue_wave": False,
                "in_event_wave": False,
            }
            for s, m, t in ev
        ]
    )
    events = pd.concat(
        [
            events,
            pd.DataFrame(
                [
                    {
                        "suburb_key": 2,
                        "m": "2022-01",
                        "event_type": "opened",
                        "left_censored": True,
                        "is_reopen": False,
                        "is_reissue_wave": False,
                        "in_event_wave": False,
                    }
                ]
            ),
        ]
    )
    sub = pd.DataFrame(
        {
            "suburb_key": [1, 2, 3],
            "council": ["A", "A", "B"],
            "metro": ["Metro"] * 3,
            "lat": [-37.8, -37.81, -37.9],
            "lon": [144.9, 144.91, 145.0],
        }
    )
    return {"obs": pd.DataFrame({"m": OBS}), "stock": pd.DataFrame(rows), "events": events, "sub": sub}


def test_label_is_a_new_opening_next_month_and_ignores_left_censored_cohort():
    df = P.build_panel(raw(), with_erp=False)
    y = df.set_index(["suburb_key", "month"])["y"]
    assert y[(1, "2022-02")] == 1  # 2022-03 opening in suburb 1
    assert y[(1, "2022-01")] == 0  # 2022-01 left-censored event is not a label for suburb 2 either
    assert y[(2, "2022-01")] == 0
    assert y[(2, "2022-08")] == 1  # 2022-09 opening in suburb 2 (label month 2022-09 is not the wave month)


def test_rows_never_span_a_missing_file_or_use_the_wave_month_as_label():
    df = P.build_panel(raw(), with_erp=False)
    assert "2022-04" not in set(df["month"])  # t=2022-04: next month 2022-05 has no file
    assert "2022-05" not in set(df["month"])  # t itself unobserved
    assert "2022-08" not in set(df["label_month"])  # the 2022-08 opening wave is not a label month
    assert df["label_month"].min() == "2022-02"


def test_label_month_after_a_gap_is_not_a_row():
    df = P.build_panel(raw(), with_erp=False)
    assert "2022-06" not in set(df["label_month"])  # that label would need t=2022-05, which has no file
    assert "2022-05" not in set(df["month"])


def test_features_at_t_do_not_change_when_future_events_change():
    a = P.build_panel(raw(), with_erp=False)
    b = P.build_panel(
        raw(extra_events=[(1, "2023-02", "opened"), (2, "2023-03", "opened"), (3, "2023-04", "closed")]), with_erp=False
    )
    cut = "2022-12"  # features at t <= cut must be identical when only events after cut+1 differ
    A = a[a["month"] <= cut].drop(columns=["y"]).reset_index(drop=True)
    B = b[b["month"] <= cut].drop(columns=["y"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(A, B)


def test_future_stock_does_not_leak_into_features():
    r1, r2 = raw(), raw()
    mask = r2["stock"]["m"] > "2022-12"
    r2["stock"].loc[mask, "n"] = 999
    a = P.build_panel(r1, with_erp=False)
    b = P.build_panel(r2, with_erp=False)
    A = a[a["month"] <= "2022-11"].drop(columns=["y"]).reset_index(drop=True)
    B = b[b["month"] <= "2022-11"].drop(columns=["y"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(A, B)


def test_split_is_chronological_with_no_label_overlap():
    df = P.build_panel(raw(), with_erp=False)
    sp = P.split_by_label_month(df, n_val=3, n_test=3)
    assert (
        sp["train"]["label_month"].max()
        < sp["val"]["label_month"].min()
        <= sp["val"]["label_month"].max()
        < sp["test"]["label_month"].min()
    )
    assert sum(len(v) for v in sp.values()) == len(df)


@pytest.mark.parametrize("a,k,b", [("2022-01", 1, "2022-02"), ("2022-12", 1, "2023-01"), ("2023-03", -4, "2022-11")])
def test_month_add(a, k, b):
    assert P.month_add(a, k) == b


def test_hash_changes_when_data_changes():
    df = P.build_panel(raw(), with_erp=False)
    h = P.sha256_frame(df)
    df2 = df.copy()
    df2.loc[0, "n_total"] += 1
    assert P.sha256_frame(df2) != h and P.sha256_frame(df.copy()) == h
