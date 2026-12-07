"""Tests for the calendar-month view, on tiny synthetic frames."""
import pandas as pd
import pytest

import monthly as mo


def collisions(rows):
    d = pd.DataFrame(rows, columns=["date", "collision_severity", "year"])
    d["month"] = pd.to_datetime(d["date"], format="%d/%m/%Y", errors="coerce").dt.month
    d = d.dropna(subset=["month"])
    d["month"] = d["month"].astype(int)
    d["ksi"] = d["collision_severity"].isin([1, 2])
    return d


def test_month_parsing_and_shares():
    # January: 100 fatal + 300 serious + 600 slight -> 40% KSI
    # July: 250 KSI + 750 slight -> 25% KSI
    rows = ([("10/01/2023", 1, 2023)] * 100 + [("11/01/2023", 2, 2023)] * 300
            + [("12/01/2023", 3, 2023)] * 600
            + [("05/07/2023", 2, 2023)] * 250 + [("06/07/2023", 3, 2023)] * 750)
    t = mo.month_table(collisions(rows), min_n=500)
    assert t["name"].tolist() == ["Jan", "Jul"]
    jan = t[t["name"] == "Jan"].iloc[0]
    assert jan["ksi_share"] == pytest.approx(0.4)
    assert jan["low"] < 0.4 < jan["high"]
    assert t[t["name"] == "Jul"].iloc[0]["ksi_share"] == pytest.approx(0.25)


def test_min_n_drops_thin_months_and_unparsed_dates_dropped():
    rows = ([("01/02/2023", 3, 2023)] * 500          # too small under min_n 1000
            + [("01/03/2023", 2, 2023)] * 1200
            + [("not a date", 2, 2023)] * 50)
    d = collisions(rows)
    assert len(d) == 1700  # the unparsed rows are gone
    t = mo.month_table(d, min_n=1000)
    assert t["name"].tolist() == ["Mar"]


def test_year_check_separates_years():
    rows = ([("01/01/2021", 2, 2021)] * 500 + [("01/01/2021", 3, 2021)] * 500
            + [("01/01/2022", 2, 2022)] * 750 + [("01/01/2022", 3, 2022)] * 250)
    y = mo.year_check(collisions(rows))
    assert y["year"].tolist() == [2021, 2022]
    assert y["ksi_share"].tolist() == pytest.approx([0.5, 0.75])


def test_loader_and_chart(tmp_path):
    pd.DataFrame({
        "date": ["10/02/2021", "15/10/2021", "bad", "05/07/2021"],
        "collision_severity": [1, 3, 2, 2],
    }).to_csv(tmp_path / "collision_2021.csv", index=False)
    d = mo.load_collisions(years=(2021,), data_dir=tmp_path)
    assert len(d) == 3 and d["month"].tolist() == [2, 10, 7]
    assert d["ksi"].tolist() == [True, False, True]

    rows = []
    for m in range(1, 13):
        day = f"15/{m:02d}/2023"
        rows += [(day, 2, 2023)] * (300 + 10 * m) + [(day, 3, 2023)] * (900 - 10 * m)
    t = mo.month_table(collisions(rows))
    assert len(t) == 12
    out = tmp_path / "m.png"
    mo.chart_months(t, out)
    assert out.stat().st_size > 5000
