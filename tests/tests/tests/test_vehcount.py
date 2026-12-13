"""Tests for the vehicle-count view, on tiny synthetic frames."""
import pandas as pd
import pytest

import vehcount as vc


def collisions(rows):
    d = pd.DataFrame(rows, columns=["collision_severity", "number_of_vehicles", "urban_or_rural_area"])
    n = pd.to_numeric(d["number_of_vehicles"], errors="coerce")
    d["group"] = n.map(vc.GROUPS).fillna("3 or more")
    d.loc[~(n >= 1), "group"] = None
    d["area"] = d["urban_or_rural_area"].map(vc.AREAS)
    d = d.dropna(subset=["group", "area"])
    d = d[d["collision_severity"].isin([1, 2, 3])]
    d["ksi"] = d["collision_severity"].isin([1, 2])
    return d


def test_groups_shares_and_unmapped_dropped():
    # Urban 1-vehicle: 100 fatal + 300 serious + 600 slight -> 40%
    rows = ([(1, 1, 1)] * 100 + [(2, 1, 1)] * 300 + [(3, 1, 1)] * 600
            + [(2, 0, 1)] * 900        # zero vehicles recorded: no group, dropped
            + [(2, -1, 1)] * 900       # DfT missing code: no group, dropped
            + [(2, 1, 3)] * 900        # unallocated area: dropped
            + [(2, 1, -1)] * 900       # unknown area: dropped
            + [(9, 1, 1)] * 900)       # severity outside 1-3: dropped
    d = collisions(rows)
    assert len(d) == 1000
    t = vc.count_table(d)
    assert len(t) == 1
    cell = t.iloc[0]
    assert cell["area"] == "Urban" and cell["group"] == "1 vehicle"
    assert cell["ksi_share"] == pytest.approx(0.4)
    assert cell["low"] < 0.4 < cell["high"]


def test_three_or_more_bucketing():
    # 600 rural collisions split 3/4/7 vehicles, all slight, plus 600 two-vehicle KSI
    rows = ([(3, 3, 2)] * 200 + [(3, 4, 2)] * 200 + [(3, 7, 2)] * 200
            + [(2, 2, 2)] * 600)
    t = vc.count_table(collisions(rows))
    rural = t.set_index("group")
    assert rural.loc["3 or more", "collisions"] == 600
    assert rural.loc["3 or more", "ksi_share"] == pytest.approx(0.0)
    assert rural.loc["2 vehicles", "ksi_share"] == pytest.approx(1.0)


def test_min_n_drops_thin_cells():
    rows = ([(2, 1, 1)] * 600 + [(3, 1, 1)] * 400     # urban 1-vehicle: kept
            + [(2, 2, 1)] * 300)                        # urban 2-vehicle: too small
    t = vc.count_table(collisions(rows), min_n=500)
    assert t["group"].tolist() == ["1 vehicle"]


def test_gap_table_in_points():
    rows = (# urban: 1-vehicle 40%, 2-vehicle 30%, 3+ 35%
            [(2, 1, 1)] * 400 + [(3, 1, 1)] * 600
            + [(2, 2, 1)] * 300 + [(3, 2, 1)] * 700
            + [(2, 5, 1)] * 350 + [(3, 5, 1)] * 650
            # rural: 1-vehicle 60%, 2-vehicle 50%, 3+ 55%
            + [(2, 1, 2)] * 600 + [(3, 1, 2)] * 400
            + [(2, 2, 2)] * 500 + [(3, 2, 2)] * 500
            + [(2, 5, 2)] * 550 + [(3, 5, 2)] * 450)
    gap = vc.gap_table(vc.count_table(collisions(rows)))
    u = gap[gap["area"] == "Urban"].iloc[0]
    r = gap[gap["area"] == "Rural"].iloc[0]
    assert u["single_gap_pts"] == pytest.approx(10.0)
    assert u["multi_gap_pts"] == pytest.approx(5.0)
    assert r["single_gap_pts"] == pytest.approx(10.0)
    assert r["multi_gap_pts"] == pytest.approx(5.0)


def test_loader_and_chart(tmp_path):
    pd.DataFrame({
        "collision_severity": [1, 3, 2, 2],
        "number_of_vehicles": [1, 2, -1, 3],
        "urban_or_rural_area": [1, 2, 1, 3],
    }).to_csv(tmp_path / "collision_2023.csv", index=False)
    d = vc.load_collisions(years=(2023,), data_dir=tmp_path)
    assert len(d) == 2  # -1 vehicles unmapped, area 3 unmapped
    assert d["ksi"].tolist() == [True, False]

    rows = []
    for area in (1, 2):
        for nveh, share in ((1, 0.3), (2, 0.2), (5, 0.25)):
            ksi_n = int(600 * share)
            rows += [(2, nveh, area)] * ksi_n + [(3, nveh, area)] * (600 - ksi_n)
    t = vc.count_table(collisions(rows))
    assert len(t) == 6
    out = tmp_path / "v.png"
    vc.chart_vehcount(t, out)
    assert out.stat().st_size > 5000
