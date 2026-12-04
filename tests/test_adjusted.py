"""Tests for the adjusted-severity view, on tiny synthetic frames."""
import pandas as pd
import pytest

import adjusted as adj


def frame(rows):
    d = pd.DataFrame(rows, columns=["collision_severity", "collision_adjusted_severity_slight",
                                    "collision_injury_based", "year"])
    d["raw_ksi"] = d["collision_severity"].isin([1, 2]).astype(float)
    d["adj_ksi"] = 1.0 - d["collision_adjusted_severity_slight"]
    d["system"] = d["collision_injury_based"].map({0: "Officer judgement", 1: "Injury-based"})
    return d


def test_fatal_collision_counts_fully_in_adjusted():
    # fatal rows carry slight = 0, so adjusted KSI probability is 1
    d = frame([(1, 0.0, 0, 2021), (3, 1.0, 0, 2021)])
    assert d["adj_ksi"].tolist() == [1.0, 0.0]


def test_year_table_raw_and_adjusted():
    rows = ([(2, 0.6, 0, 2021)] * 50 + [(3, 0.9, 0, 2021)] * 50     # raw 50%, adjusted 25%?
            + [(2, 0.5, 0, 2022)] * 100)
    y = adj.year_table(frame(rows)).set_index("year")
    assert y.loc[2021, "raw"] == pytest.approx(0.5)
    assert y.loc[2021, "adjusted"] == pytest.approx((0.4 * 50 + 0.1 * 50) / 100)
    assert y.loc[2021, "raw_low"] < 0.5 < y.loc[2021, "raw_high"]
    assert y.loc[2022, "adjusted"] == pytest.approx(0.5)


def test_rise_in_points():
    y = pd.DataFrame({"year": [2021, 2023], "raw": [0.20, 0.23], "adjusted": [0.24, 0.255]})
    assert adj.rise(y, "raw") == pytest.approx(3.0)
    assert adj.rise(y, "adjusted") == pytest.approx(1.5)


def test_system_table_splits_systems():
    rows = [(3, 0.9, 1, 2023)] * 10 + [(2, 0.7, 0, 2023)] * 10
    s = adj.system_table(frame(rows)).set_index("system")
    assert s.loc["Injury-based", "raw"] == 0.0
    assert s.loc["Officer judgement", "raw"] == 1.0
    assert s.loc["Officer judgement", "adjusted"] == pytest.approx(0.3)


def test_loader_filters_and_chart(tmp_path):
    pd.DataFrame({"collision_severity": [1, 3, 2, 3], "collision_adjusted_severity_slight": [0.0, 1.0, -1.0, 0.8],
                  "collision_injury_based": [0, 1, 0, 2]}).to_csv(tmp_path / "collision_2023.csv", index=False)
    d = adj.load_collisions(years=(2023,), data_dir=tmp_path)
    assert len(d) == 2 and d["adj_ksi"].tolist() == [1.0, 0.0]  # bad probability and bad flag rows dropped
    rows = []
    for yr in (2021, 2022, 2023):
        for sysflag in (0, 1):
            rows += [(2, 0.6, sysflag, yr)] * 30 + [(3, 0.95, sysflag, yr)] * 70
    c = frame(rows)
    out = tmp_path / "a.png"
    adj.chart_adjusted(adj.year_table(c), adj.system_table(c), out)
    assert out.stat().st_size > 5000
