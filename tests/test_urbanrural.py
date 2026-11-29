"""Tests for the urban/rural severity view, on tiny synthetic frames."""
import pandas as pd
import pytest

import urbanrural as ur


def collisions(rows):
    d = pd.DataFrame(rows, columns=["collision_severity", "urban_or_rural_area",
                                    "speed_limit", "year"])
    d["ksi"] = d["collision_severity"].isin([1, 2])
    d["area"] = d["urban_or_rural_area"].map(ur.AREA_NAMES)
    return d


def test_ksi_share_by_area():
    rows = ([(2, 1, 30, 2023)] * 30 + [(3, 1, 30, 2023)] * 70   # urban 30% KSI
            + [(2, 2, 60, 2023)] * 60 + [(3, 2, 60, 2023)] * 40)  # rural 60% KSI
    g = ur.area_table(collisions(rows))
    u = g[g["area"] == "Urban"].iloc[0]
    r = g[g["area"] == "Rural"].iloc[0]
    assert u["ksi_share"] == pytest.approx(0.30)
    assert r["ksi_share"] == pytest.approx(0.60)
    assert u["low"] < 0.30 < u["high"]


def test_speed_bands_and_min_n():
    # 600 urban slow (10% KSI), 600 rural fast (50% KSI),
    # plus 100 rural slow - below the default min_n, must be dropped.
    rows = ([(3, 1, 30, 2023)] * 540 + [(2, 1, 30, 2023)] * 60
            + [(3, 2, 60, 2022)] * 300 + [(2, 2, 60, 2022)] * 300
            + [(3, 2, 30, 2021)] * 100)
    g = ur.speed_table(collisions(rows))
    slow = g[g["band"] == "30 mph or less"]
    assert set(slow["area"]) == {"Urban"}  # rural slow band dropped by min_n
    fast = g[(g["band"] == "60 mph or more") & (g["area"] == "Rural")].iloc[0]
    assert fast["ksi_share"] == pytest.approx(0.50)
    # band order preserved
    assert list(g["band"].cat.categories) == [b for b, _ in ur.SPEED_BANDS]


def test_loader_drops_unallocated_and_bad_speed(tmp_path):
    pd.DataFrame({
        "collision_severity": [1, 3, 2, 3],
        "urban_or_rural_area": [1, 2, 3, -1],
        "speed_limit": [30, 60, -1, 40],
    }).to_csv(tmp_path / "collision_2023.csv", index=False)
    d = ur.load_collisions(years=(2023,), data_dir=tmp_path)
    # unallocated (3), missing (-1) and bad speed limit (-1) all dropped
    assert len(d) == 2
    assert set(d["area"]) == {"Urban", "Rural"}
    assert d["ksi"].tolist() == [True, False]


def test_chart_writes_png(tmp_path):
    rows = ([(3, 1, 30, 2021)] * 900 + [(2, 1, 30, 2021)] * 100
            + [(3, 2, 60, 2021)] * 400 + [(2, 2, 60, 2021)] * 600
            + [(3, 1, 40, 2022)] * 700 + [(2, 1, 40, 2022)] * 300
            + [(3, 2, 70, 2022)] * 300 + [(2, 2, 70, 2022)] * 700)
    col = collisions(rows)
    out = tmp_path / "ur.png"
    ur.chart_urbanrural(ur.area_table(col), ur.speed_table(col), out)
    assert out.exists() and out.stat().st_size > 5000
