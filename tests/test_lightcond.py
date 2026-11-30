"""Tests for the light-conditions view, on tiny synthetic frames."""
import pandas as pd
import pytest

import lightcond as lc


def collisions(rows):
    d = pd.DataFrame(rows, columns=["collision_severity", "urban_or_rural_area", "light_conditions"])
    d["light"] = d["light_conditions"].map(lc.GROUPS)
    d["area"] = d["urban_or_rural_area"].map(lc.AREA_NAMES)
    d["ksi"] = d["collision_severity"].isin([1, 2])
    return d.dropna(subset=["light"])


def test_unlit_codes_merge_and_unknown_dropped():
    rows = ([(2, 2, 6)] * 300 + [(3, 2, 5)] * 300 + [(3, 2, 7)] * 600)
    d = collisions(rows)
    assert len(d) == 600  # code 7 dropped
    t = lc.light_table(d)
    assert list(t["light"]) == ["Dark, lights unlit or none"]
    assert t.iloc[0]["ksi_share"] == pytest.approx(0.5)


def test_share_and_interval_by_group():
    rows = ([(3, 1, 1)] * 800 + [(2, 1, 1)] * 200      # daylight 20%
            + [(3, 1, 4)] * 600 + [(2, 1, 4)] * 400)   # lit dark 40%
    t = lc.light_table(collisions(rows))
    day = t[t["light"] == "Daylight"].iloc[0]
    assert day["ksi_share"] == pytest.approx(0.2)
    assert day["low"] < 0.2 < day["high"]
    assert t[t["light"] == "Dark, street lights lit"].iloc[0]["ksi_share"] == pytest.approx(0.4)


def test_min_n_and_area_split():
    rows = ([(2, 1, 1)] * 600 + [(3, 2, 1)] * 600 + [(2, 2, 6)] * 100)
    t = lc.light_table(collisions(rows), by_area=True)
    assert len(t) == 2  # 100-collision rural-unlit group dropped
    assert t[t["area"] == "Urban"].iloc[0]["ksi_share"] == pytest.approx(1.0)


def test_loader_and_chart(tmp_path):
    pd.DataFrame({"collision_severity": [1, 3, 3, 2], "urban_or_rural_area": [1, 2, 1, 2],
                  "light_conditions": [1, 6, 7, 4]}).to_csv(tmp_path / "collision_2023.csv", index=False)
    d = lc.load_collisions(years=(2023,), data_dir=tmp_path)
    assert len(d) == 3
    rows = []
    for area in (1, 2):
        for light in (1, 4, 6):
            rows += [(2, area, light)] * 300 + [(3, area, light)] * 500
    c = collisions(rows)
    out = tmp_path / "l.png"
    lc.chart_light(lc.light_table(c), lc.light_table(c, by_area=True), out)
    assert out.stat().st_size > 5000
