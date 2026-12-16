"""Tests for the junction view, on tiny synthetic frames."""
import pandas as pd
import pytest

import junction as jx


def collisions(rows):
    return jx.prepare(pd.DataFrame(rows, columns=["collision_severity", "junction_detail_historic"]))


def test_grouping_rules_and_drops():
    rows = [(2, 1), (3, 2), (2, 5), (3, 0), (2, -1), (3, 99), (9, 3)]
    d = collisions(rows)
    assert d["junction"].tolist() == ["Roundabout", "Mini-roundabout", "Slip road", "Away from junction"]
    assert d["ksi"].tolist() == [True, False, True, False]


def test_shares_and_interval():
    rows = [(1, 6)] * 100 + [(2, 6)] * 300 + [(3, 6)] * 600  # 40%
    t = jx.junction_table(collisions(rows))
    cell = t[t["junction"] == "Crossroads"].iloc[0]
    assert cell["ksi_share"] == pytest.approx(0.4)
    assert cell["low"] < 0.4 < cell["high"]


def test_min_n_drops_thin_groups():
    rows = [(2, 3)] * 600 + [(2, 7)] * 300
    t = jx.junction_table(collisions(rows), min_n=500)
    assert t["junction"].tolist() == ["T or staggered"]


def test_gap_table_against_not_at_junction():
    rows = ([(2, 0)] * 500 + [(3, 0)] * 500      # not at junction 50%
            + [(2, 3)] * 300 + [(3, 3)] * 700)  # T or staggered 30%
    t = jx.junction_table(collisions(rows))
    gap = jx.gap_table(t).set_index("junction")["gap_vs_not_at_junction_pts"]
    assert gap["T or staggered"] == pytest.approx(-20.0)
    assert gap["Away from junction"] == pytest.approx(0.0)


def test_loader_and_chart(tmp_path):
    pd.DataFrame({
        "collision_severity": [1, 3, 2, 2],
        "junction_detail_historic": [3, 1, -1, 6],
    }).to_csv(tmp_path / "collision_2023.csv", index=False)
    d = jx.load_collisions(years=(2023,), data_dir=tmp_path)
    assert len(d) == 3  # jd=-1 dropped
    assert d["junction"].tolist() == ["T or staggered", "Roundabout", "Crossroads"]

    rows = []
    for code, share in ((1, 0.1), (3, 0.25), (6, 0.3), (0, 0.4)):
        ksi_n = int(600 * share)
        rows += [(2, code)] * ksi_n + [(3, code)] * (600 - ksi_n)
    t = jx.junction_table(collisions(rows))
    assert len(t) == 4
    out = tmp_path / "j.png"
    jx.chart_junction(t, out)
    assert out.stat().st_size > 5000
