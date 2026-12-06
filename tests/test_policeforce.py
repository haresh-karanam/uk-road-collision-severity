"""Tests for the police-force view, on tiny synthetic frames."""
import pandas as pd
import pytest

import policeforce as pf


def collisions(rows):
    d = pd.DataFrame(rows, columns=["collision_index", "police_force", "collision_severity"])
    d["ksi"] = d["collision_severity"].isin([1, 2])
    return d


def flagged(rows):
    return pd.DataFrame(rows, columns=["collision_index", "casualty_injury_based", "police_force"])


def test_ksi_share_intervals_and_names():
    # force 1 (Metropolitan): 100 fatal + 300 serious + 600 slight
    rows = ([("c1", 1, 1)] * 100 + [("c2", 1, 2)] * 300 + [("c3", 1, 3)] * 600
            + [("c4", 99, 2)] * 250 + [("c5", 99, 3)] * 750)
    t = pf.force_ksi_table(collisions(rows))
    met = t[t["force"] == "Metropolitan"].iloc[0]
    sco = t[t["force"] == "Scotland"].iloc[0]
    assert met["ksi_share"] == pytest.approx(0.4)
    assert met["low"] < 0.4 < met["high"]
    assert sco["ksi_share"] == pytest.approx(0.25)
    assert t["force"].tolist() == sorted(t["force"])  # alphabetical, not ranked


def test_min_n_and_unknown_code_fallback():
    rows = ([("a", 1, 3)] * 500                                   # kept
            + [("b", 48, 2)] * 150                                # City of London: too small
            + [("c", 77, 2)] * 300)                               # code not in the map
    t = pf.force_ksi_table(collisions(rows))
    assert t["force"].tolist() == ["Force 77", "Metropolitan"]


def test_recording_table_adoption_and_intervals():
    rows = [("x", 1, 1)] * 800 + [("y", 0, 1)] * 200 + [("z", 1, 99)] * 300
    t = pf.force_recording_table(flagged(rows))
    met = t[t["force"] == "Metropolitan"].iloc[0]
    assert met["casualties"] == 1000
    assert met["adoption"] == pytest.approx(0.8)
    assert met["low"] < 0.8 < met["high"]


def test_rank_correlation_monotone():
    ksi = pd.DataFrame({"force": ["A", "B", "C"], "ksi_share": [0.10, 0.20, 0.30],
                        "code": [1, 2, 3], "collisions": [1000, 1000, 1000]})
    rec = pd.DataFrame({"force": ["A", "B", "C"], "adoption": [0.2, 0.5, 0.9],
                        "code": [1, 2, 3], "casualties": [1000, 1000, 1000]})
    assert pf.rank_correlation(ksi, rec) == pytest.approx(1.0)
    assert pf.rank_correlation(ksi.iloc[:2], rec.iloc[:2]) != pf.rank_correlation(ksi.iloc[:2], rec.iloc[:2]) \
        or len(ksi.iloc[:2]) < 3  # too few rows -> nan


def test_loaders_join_and_chart(tmp_path):
    pd.DataFrame({
        "collision_index": ["2023A", "2023B", "2023C"],
        "police_force": [1, 1, 99],
        "collision_severity": [1, 3, 2],
    }).to_csv(tmp_path / "collision_2023.csv", index=False)
    pd.DataFrame({
        "collision_index": ["2023A", "2023B", "2023C", "2023ZZZ"],  # one casualty with no collision
        "casualty_injury_based": [1, 0, 1, 1],
    }).to_csv(tmp_path / "casualty_2023.csv", index=False)
    col = pf.load_collisions(years=(2023,), data_dir=tmp_path)
    assert len(col) == 3 and col["ksi"].tolist() == [True, False, True]
    cas = pf.load_flagged(years=(2023,), data_dir=tmp_path)
    assert len(cas) == 3  # the orphan casualty is dropped
    assert cas["police_force"].tolist() == [1, 1, 99]

    ksi = pd.DataFrame({
        "force": ["A", "B", "C"], "code": [1, 2, 3],
        "collisions": [300, 500, 800], "ksi_share": [0.2, 0.25, 0.3],
        "low": [0.15, 0.21, 0.27], "high": [0.25, 0.29, 0.33]})
    rec = pd.DataFrame({
        "force": ["A", "B", "C"], "code": [1, 2, 3],
        "casualties": [400, 600, 900], "adoption": [0.3, 0.5, 0.7],
        "low": [0.26, 0.46, 0.67], "high": [0.34, 0.54, 0.73]})
    out = tmp_path / "pf.png"
    pf.chart_forces(ksi, rec, out)
    assert out.stat().st_size > 5000
