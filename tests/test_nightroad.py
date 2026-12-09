"""Tests for the road-class-by-light view, on tiny synthetic frames."""
import pandas as pd
import pytest

import nightroad as nr


def collisions(rows):
    d = pd.DataFrame(rows, columns=["collision_severity", "first_road_class", "light_conditions"])
    d["road_class"] = d["first_road_class"].map(nr.rcl.CLASSES)
    d["light"] = d["light_conditions"].map(nr.lc.GROUPS)
    d = d.dropna(subset=["road_class", "light"])
    d["ksi"] = d["collision_severity"].isin([1, 2])
    return d


def test_shares_intervals_and_unmapped_dropped():
    # Motorway daylight: 100 fatal + 300 serious + 600 slight -> 40%
    rows = ([(1, 1, 1)] * 100 + [(2, 1, 1)] * 300 + [(3, 1, 1)] * 600
            + [(2, 2, 1)] * 900        # A(M) road class: not mapped, dropped
            + [(2, 1, -1)] * 900       # unknown light: dropped
            + [(2, 1, 7)] * 900)       # "lighting unknown": not mapped, dropped
    d = collisions(rows)
    assert len(d) == 1000
    t = nr.night_table(d)
    assert len(t) == 1
    cell = t.iloc[0]
    assert cell["road_class"] == "Motorway" and cell["light"] == "Daylight"
    assert cell["ksi_share"] == pytest.approx(0.4)
    assert cell["low"] < 0.4 < cell["high"]


def test_min_n_drops_thin_cells():
    rows = ([(2, 3, 1)] * 600 + [(3, 3, 1)] * 400     # A road daylight: kept
            + [(2, 3, 5)] * 300)                        # A road unlit: too small
    t = nr.night_table(collisions(rows), min_n=500)
    assert t["light"].tolist() == ["Daylight"]


def test_premium_table_gaps_in_points():
    rows = ([(2, 3, 1)] * 300 + [(3, 3, 1)] * 700      # A daylight 30%
            + [(2, 3, 4)] * 400 + [(3, 3, 4)] * 600     # A lit dark 40%
            + [(2, 3, 5)] * 600 + [(3, 3, 5)] * 400)    # A unlit dark 60%
    prem = nr.premium_table(nr.night_table(collisions(rows)))
    row = prem[prem["road_class"] == "A road"].iloc[0]
    assert row["lit_gap_pts"] == pytest.approx(10.0)
    assert row["unlit_gap_pts"] == pytest.approx(30.0)


def test_loader_and_chart(tmp_path):
    pd.DataFrame({
        "collision_severity": [1, 3, 2, 2],
        "first_road_class": [1, 3, 2, 1],
        "light_conditions": [1, 4, 5, -1],
    }).to_csv(tmp_path / "collision_2023.csv", index=False)
    d = nr.load_collisions(years=(2023,), data_dir=tmp_path)
    assert len(d) == 2  # class 2 unmapped, light -1 unmapped
    assert d["ksi"].tolist() == [True, False]

    rows = []
    for rc_code in (1, 3, 4, 5, 6):
        for light_code, share in ((1, 0.2), (4, 0.22), (5, 0.35)):
            ksi_n = int(600 * share)
            rows += [(2, rc_code, light_code)] * ksi_n + [(3, rc_code, light_code)] * (600 - ksi_n)
    t = nr.night_table(collisions(rows))
    assert len(t) == 15
    out = tmp_path / "n.png"
    nr.chart_nightroad(t, out)
    assert out.stat().st_size > 5000
