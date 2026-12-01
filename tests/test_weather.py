"""Tests for the weather / road-surface view, on tiny synthetic frames."""
import pandas as pd
import pytest

import weather as wx


def collisions(rows):
    d = pd.DataFrame(rows, columns=["collision_severity", "weather_conditions",
                                    "road_surface_conditions"])
    d["weather"] = d["weather_conditions"].map(wx.WEATHER)
    d["surface"] = d["road_surface_conditions"].map(wx.SURFACE)
    d["ksi"] = d["collision_severity"].isin([1, 2])
    return d


def test_snow_and_wind_codes_merge_and_unknown_dropped():
    rows = ([(2, 3, 1)] * 300 + [(3, 6, 1)] * 300      # snowing 3 + 6 -> one group of 600
            + [(3, 9, 1)] * 900 + [(3, 8, 1)] * 900)   # unknown / other dropped
    t = wx.share_table(collisions(rows), "weather", wx.WEATHER_ORDER)
    assert list(t["weather"]) == ["Snowing"]
    assert t.iloc[0]["collisions"] == 600
    assert t.iloc[0]["ksi_share"] == pytest.approx(0.5)


def test_share_interval_and_min_n():
    rows = ([(3, 1, 1)] * 800 + [(2, 1, 1)] * 200      # fine 20%
            + [(2, 7, 1)] * 100)                       # fog 100 collisions: below min_n
    t = wx.share_table(collisions(rows), "weather", wx.WEATHER_ORDER)
    assert list(t["weather"]) == ["Fine"]
    r = t.iloc[0]
    assert r["ksi_share"] == pytest.approx(0.2) and r["low"] < 0.2 < r["high"]


def test_surface_groups_and_order():
    rows = ([(3, 1, 2)] * 600 + [(3, 1, 1)] * 600 + [(2, 1, 4)] * 600 + [(3, 1, 5)] * 900)
    t = wx.share_table(collisions(rows), "surface", wx.SURFACE_ORDER)
    assert [str(v) for v in t["surface"]] == ["Dry", "Wet or damp", "Frost or ice"]  # flood dropped


def test_loader_and_chart(tmp_path):
    pd.DataFrame({"collision_severity": [1, 3, 3], "weather_conditions": [1, 2, 9],
                  "road_surface_conditions": [1, 2, 9]}).to_csv(tmp_path / "collision_2023.csv", index=False)
    d = wx.load_collisions(years=(2023,), data_dir=tmp_path)
    assert d["weather"].tolist()[:2] == ["Fine", "Raining"] and pd.isna(d["weather"].iloc[2])
    rows = []
    for w in (1, 2, 4, 3, 7):
        for sf in (1, 2, 4, 3):
            rows += [(2, w, sf)] * 150 + [(3, w, sf)] * 350
    c = collisions(rows)
    out = tmp_path / "w.png"
    wx.chart_weather(wx.share_table(c, "weather", wx.WEATHER_ORDER),
                     wx.share_table(c, "surface", wx.SURFACE_ORDER), out)
    assert out.stat().st_size > 5000
