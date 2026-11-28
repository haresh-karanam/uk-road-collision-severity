"""Tests for the recording-change view, on tiny synthetic frames."""
import pandas as pd
import pytest

import recording as rc


def casualties(rows):
    d = pd.DataFrame(rows, columns=["casualty_severity", "casualty_injury_based", "year"])
    d["ksi"] = d["casualty_severity"].isin([1, 2])
    return d


def test_ksi_flag_and_exclusion_of_slight():
    # loader covered separately below; check the KSI logic via the table
    cas = casualties([(1, 1, 2021), (2, 1, 2021), (3, 1, 2021)])
    g = rc.recording_table(cas)
    row = g.iloc[0]
    assert row["casualties"] == 3
    assert row["ksi_share"] == pytest.approx(2 / 3)  # the slight casualty is not KSI


def test_adoption_and_split_by_flag():
    rows = ([(2, 1, 2021)] * 80 + [(3, 1, 2021)] * 20   # injury-based: 80% KSI
            + [(2, 0, 2021)] * 40 + [(3, 0, 2021)] * 60)  # officer: 40% KSI
    g = rc.recording_table(casualties(rows))
    ib = g[(g["year"] == 2021) & (g["injury_based"] == 1)].iloc[0]
    off = g[(g["year"] == 2021) & (g["injury_based"] == 0)].iloc[0]
    assert ib["adoption"] == pytest.approx(0.5)  # 100 of 200 flagged
    assert ib["ksi_share"] == pytest.approx(0.80)
    assert off["ksi_share"] == pytest.approx(0.40)
    assert ib["low"] < 0.80 < ib["high"]


def test_loader_reads_years_and_flags(tmp_path):
    for y, sev in ((2021, [1, 3]), (2022, [2, 3, 3])):
        pd.DataFrame({"casualty_severity": sev,
                      "casualty_injury_based": [1] * len(sev)}).to_csv(
            tmp_path / f"casualty_{y}.csv", index=False)
    d = rc.load_flagged(years=(2021, 2022), data_dir=tmp_path)
    assert set(d["year"]) == {2021, 2022}
    assert d["ksi"].tolist() == [True, False, True, False, False]


def test_chart_writes_png(tmp_path):
    rows = ([(2, 1, 2021)] * 40 + [(3, 1, 2021)] * 10
            + [(2, 0, 2021)] * 20 + [(3, 0, 2021)] * 30
            + [(2, 1, 2022)] * 50 + [(3, 1, 2022)] * 10
            + [(2, 0, 2022)] * 20 + [(3, 0, 2022)] * 20)
    g = rc.recording_table(casualties(rows))
    out = tmp_path / "recording.png"
    rc.chart_recording(g, out)
    assert out.exists() and out.stat().st_size > 5000
