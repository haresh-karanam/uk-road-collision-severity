"""Tests for the monthly casualty-mix view, on tiny synthetic frames."""
import pandas as pd
import pytest

import monthmix as mm


def casualties(rows):
    d = pd.DataFrame(rows, columns=["casualty_severity", "casualty_type", "month"])
    d["group"] = d["casualty_type"].map(mm.hh.TYPE_TO_GROUP)
    d = d.dropna(subset=["group"])
    d["ksi"] = d["casualty_severity"].isin([1, 2])
    d["month"] = d["month"].astype(int)
    return d


def test_vru_share_and_intervals():
    # January: 400 pedestrians (type 0) + 600 car occupants (type 9) -> 40% VRU
    rows = [(3, 0, 1)] * 400 + [(3, 9, 1)] * 600
    t = mm.vru_table(casualties(rows))
    assert t["month"].tolist() == [1]
    jan = t.iloc[0]
    assert jan["vru_share"] == pytest.approx(0.4)
    assert jan["low"] < 0.4 < jan["high"]


def test_month_group_table_min_n_and_intervals():
    rows = ([(2, 1, 7)] * 600 + [(3, 1, 7)] * 400      # cyclists July: 60% KSI
            + [(2, 4, 7)] * 300)                        # bus/coach July: too small
    t = mm.month_group_table(casualties(rows), min_n=500)
    assert t["group"].tolist() == ["Pedal cyclist"]
    cyc = t.iloc[0]
    assert cyc["ksi_share"] == pytest.approx(0.6)
    assert cyc["low"] < 0.6 < cyc["high"]


def test_decompose_pure_mix_and_pure_within():
    # Two groups, two months. Pure mix: severities fixed, shares move.
    rows = ([(2, 1, 1)] * 100 + [(3, 1, 1)] * 100       # Jan: cyclists 50% KSI, 20% of casualties
            + [(3, 9, 1)] * 800                          # Jan: cars 0% KSI, 80%
            + [(2, 1, 8)] * 400 + [(3, 1, 8)] * 400      # Aug: cyclists 50% KSI, 80%
            + [(3, 9, 8)] * 200)                         # Aug: cars 0% KSI, 20%
    d = mm.decompose(casualties(rows), 1, 8)
    assert d["rise"] == pytest.approx(0.5 * 0.8 + 0 - (0.5 * 0.2 + 0))
    assert d["mix"] == pytest.approx(d["rise"])
    assert d["within"] == pytest.approx(0.0, abs=1e-12)
    assert d["mix"] + d["within"] == pytest.approx(d["rise"])

    # Pure within: shares fixed, severities move.
    rows = ([(2, 1, 1)] * 100 + [(3, 1, 1)] * 100        # Jan cyclists 50%
            + [(3, 9, 1)] * 800                           # Jan cars 0%
            + [(2, 1, 8)] * 200                           # Aug cyclists 100%
            + [(2, 9, 8)] * 400 + [(3, 9, 8)] * 400)      # Aug cars 50%
    d = mm.decompose(casualties(rows), 1, 8)
    assert d["within"] == pytest.approx(d["rise"])
    assert d["mix"] == pytest.approx(0.0, abs=1e-12)
    assert d["mix"] + d["within"] == pytest.approx(d["rise"])


def test_decompose_identity_when_both_move():
    # Shares AND severities move: mix + within must still equal the rise.
    rows = ([(2, 1, 1)] * 150 + [(3, 1, 1)] * 50         # Jan cyclists 75%, share 0.2
            + [(2, 9, 1)] * 200 + [(3, 9, 1)] * 600       # Jan cars 25%, share 0.8
            + [(2, 1, 8)] * 320 + [(3, 1, 8)] * 80        # Aug cyclists 80%, share 0.4
            + [(2, 9, 8)] * 300 + [(3, 9, 8)] * 300)      # Aug cars 50%, share 0.6
    d = mm.decompose(casualties(rows), 1, 8)
    assert d["mix"] != pytest.approx(0.0, abs=1e-9)
    assert d["within"] != pytest.approx(0.0, abs=1e-9)
    assert d["mix"] + d["within"] == pytest.approx(d["rise"])


def test_loaders_and_chart(tmp_path):
    pd.DataFrame({
        "collision_index": ["c1", "c2", "c3"],
        "date": ["10/01/2023", "bad", "05/08/2023"],
    }).to_csv(tmp_path / "collision_2023.csv", index=False)
    pd.DataFrame({
        "collision_index": ["c1", "c2", "c3", "cX"],
        "casualty_severity": [1, 2, 3, 2],
        "casualty_type": [1, 0, 9, 1],
    }).to_csv(tmp_path / "casualty_2023.csv", index=False)
    cas = mm.load_casualties(years=(2023,), data_dir=tmp_path)
    assert len(cas) == 2  # c2's date is unparsed, cX has no collision
    assert cas["month"].tolist() == [1, 8]

    vru = pd.DataFrame({
        "month": list(range(1, 13)), "name": [mm.MONTH_NAMES[m] for m in range(1, 13)],
        "casualties": [1000] * 12, "vru_share": [0.35 + 0.005 * m for m in range(1, 13)],
        "low": [0.33] * 12, "high": [0.44] * 12})
    mg_rows = []
    for m in range(1, 13):
        for g in mm.GROUPS:
            mg_rows.append({"month": m, "group": g, "casualties": 600,
                            "ksi_share": 0.2, "low": 0.17, "high": 0.23})
    out = tmp_path / "mm.png"
    mm.chart_mix(vru, pd.DataFrame(mg_rows), out)
    assert out.stat().st_size > 5000
