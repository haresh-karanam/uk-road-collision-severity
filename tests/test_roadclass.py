"""Tests for the road-class view, on tiny synthetic frames."""
import pandas as pd
import pytest

import roadclass as rcl


def collisions(rows):
    d = pd.DataFrame(rows, columns=["collision_severity", "urban_or_rural_area", "first_road_class"])
    d["road_class"] = d["first_road_class"].map(rcl.CLASSES)
    d = d.dropna(subset=["road_class"])
    d["area"] = d["urban_or_rural_area"].map(rcl.AREA_NAMES)
    d["ksi"] = d["collision_severity"].isin([1, 2])
    return d


def test_am_and_missing_classes_dropped():
    d = collisions([(2, 1, 2)] * 700 + [(2, 1, -1)] * 700 + [(3, 1, 3)] * 700)
    assert len(d) == 700 and set(d["road_class"]) == {"A road"}


def test_share_interval_and_order():
    rows = ([(2, 1, 3)] * 200 + [(3, 1, 3)] * 800        # A road 20%
            + [(2, 1, 1)] * 300 + [(3, 1, 1)] * 700)     # motorway 30%
    t = rcl.class_table(collisions(rows))
    assert list(t["road_class"]) == ["Motorway", "A road"]  # fixed order, not alphabetical
    a = t[t["road_class"] == "A road"].iloc[0]
    assert a["ksi_share"] == pytest.approx(0.2) and a["low"] < 0.2 < a["high"]


def test_min_n_and_area_split():
    rows = ([(2, 1, 4)] * 600 + [(3, 2, 4)] * 600 + [(2, 2, 5)] * 100)
    t = rcl.class_table(collisions(rows), by_area=True)
    assert len(t) == 2  # 100-collision C-road group dropped
    assert t[t["area"] == "Urban"].iloc[0]["ksi_share"] == pytest.approx(1.0)


def test_loader_and_chart(tmp_path):
    pd.DataFrame({"collision_severity": [1, 3, 3, 2], "urban_or_rural_area": [1, 2, 1, 2],
                  "first_road_class": [3, 6, 2, -1]}).to_csv(tmp_path / "collision_2023.csv", index=False)
    d = rcl.load_collisions(years=(2023,), data_dir=tmp_path)
    assert d["road_class"].tolist() == ["A road", "Unclassified"]
    rows = []
    for cls in (1, 3, 4, 5, 6):
        for area in (1, 2):
            rows += [(2, area, cls)] * 200 + [(3, area, cls)] * 400
    c = collisions(rows)
    out = tmp_path / "r.png"
    rcl.chart_roadclass(rcl.class_table(c), rcl.class_table(c, by_area=True), out)
    assert out.stat().st_size > 5000
