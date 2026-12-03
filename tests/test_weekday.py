"""Tests for the day-of-week view, on tiny synthetic frames."""
import pandas as pd
import pytest

import weekday as wd


def collisions(rows):
    d = pd.DataFrame(rows, columns=["collision_severity", "day_of_week", "year"])
    d["day"] = d["day_of_week"].map(wd.DAY_NAMES)
    d["ksi"] = d["collision_severity"].isin([1, 2])
    return d


def test_monday_first_and_sunday_code_is_one():
    rows = [(3, c, 2023) for c in range(1, 8)] * 5
    t = wd.day_table(collisions(rows))
    assert list(t["day"]) == wd.ORDER
    assert t["collisions"].tolist() == [5] * 7
    assert wd.DAY_NAMES[1] == "Sun" and wd.DAY_NAMES[7] == "Sat"


def test_share_and_interval():
    rows = [(2, 1, 2023)] * 30 + [(3, 1, 2023)] * 70 + [(3, 2, 2023)] * 100  # Sun 30%, Mon 0%
    t = wd.day_table(collisions(rows)).set_index("day")
    assert t.loc["Sun", "ksi_share"] == pytest.approx(0.3)
    assert t.loc["Sun", "low"] < 0.3 < t.loc["Sun", "high"]
    assert t.loc["Mon", "ksi_share"] == 0


def test_year_table_splits_years():
    rows = [(2, 1, 2021)] * 2 + [(3, 1, 2021)] * 2 + [(2, 1, 2022)] * 3 + [(3, 1, 2022)]
    y = wd.year_table(collisions(rows))
    assert y["year"].tolist() == [2021, 2022]
    assert y["ksi_share"].tolist() == pytest.approx([0.5, 0.75])


def test_loader_drops_bad_day_and_chart(tmp_path):
    pd.DataFrame({"collision_severity": [1, 3, 3], "day_of_week": [1, 4, -1]}).to_csv(
        tmp_path / "collision_2023.csv", index=False)
    d = wd.load_collisions(years=(2023,), data_dir=tmp_path)
    assert d["day"].tolist() == ["Sun", "Wed"] and d["ksi"].tolist() == [True, False]
    c = collisions([(2, k, 2023) for k in range(1, 8)] * 20 + [(3, k, 2023) for k in range(1, 8)] * 40)
    out = tmp_path / "w.png"
    wd.chart_weekday(wd.day_table(c), out)
    assert out.stat().st_size > 5000
