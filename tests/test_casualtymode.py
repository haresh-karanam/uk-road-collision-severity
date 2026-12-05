"""Tests for the casualty-mode view, on tiny synthetic frames."""
import pandas as pd
import pytest

import casualtymode as cm


def casualties(rows):
    d = pd.DataFrame(rows, columns=["casualty_severity", "casualty_type", "year"])
    d["group"] = d["casualty_type"].map(cm.hh.TYPE_TO_GROUP)
    d = d.dropna(subset=["group"])
    d["ksi"] = d["casualty_severity"].isin([1, 2])
    d["fatal"] = d["casualty_severity"] == 1
    return d


def test_ksi_share_and_fatal_among_ksi():
    # 1000 pedestrians (type 0): 100 fatal, 300 serious, 600 slight
    rows = [(1, 0, 2023)] * 100 + [(2, 0, 2023)] * 300 + [(3, 0, 2023)] * 600
    t = cm.mode_table(casualties(rows)).iloc[0]
    assert t["ksi_share"] == pytest.approx(0.4)
    assert t["fatal_of_ksi"] == pytest.approx(0.25)
    assert t["low"] < 0.4 < t["high"] and t["fatal_low"] < 0.25 < t["fatal_high"]


def test_min_n_and_order_and_unknown_dropped():
    rows = ([(3, 9, 2023)] * 600 + [(2, 1, 2023)] * 600 + [(3, 0, 2023)] * 100   # pedestrian too small
            + [(3, 99, 2023)] * 900)                                              # unknown type
    t = cm.mode_table(casualties(rows))
    assert [str(g) for g in t["group"]] == ["Pedal cyclist", "Car or taxi occupant"]


def test_year_check_splits_years():
    rows = [(2, 0, 2021)] * 500 + [(3, 0, 2021)] * 500 + [(2, 0, 2022)] * 750 + [(3, 0, 2022)] * 250
    y = cm.year_check(casualties(rows))
    assert y["year"].tolist() == [2021, 2022]
    assert y["ksi_share"].tolist() == pytest.approx([0.5, 0.75])


def test_loader_and_chart(tmp_path):
    pd.DataFrame({"casualty_severity": [1, 3, 2, 3], "casualty_type": [0, 9, 1, 0]}).to_csv(
        tmp_path / "casualty_2023.csv", index=False)
    d = cm.load_casualties(years=(2023,), data_dir=tmp_path)
    assert len(d) == 4 and d["fatal"].tolist() == [True, False, False, False]
    rows = []
    for code in (0, 1, 2, 9, 10, 19):
        rows += [(1, code, 2023)] * 30 + [(2, code, 2023)] * 170 + [(3, code, 2023)] * 400
    t = cm.mode_table(casualties(rows))
    out = tmp_path / "c.png"
    cm.chart_modes(t, out)
    assert out.stat().st_size > 5000
