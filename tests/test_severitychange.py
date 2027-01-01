"""Tests for the year-on-year severity change test."""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import severitychange as sc

DATA = Path(__file__).resolve().parent.parent / "data"


def write_year(directory: Path, year: int, rows: list[tuple[int, int]]) -> None:
    """rows of (collision_severity, urban_or_rural_area)."""
    pd.DataFrame(rows, columns=["collision_severity", "urban_or_rural_area"]).to_csv(
        directory / f"collision_{year}.csv", index=False)


def test_wilson_interval_for_a_half_share():
    low, high = sc.wilson(50, 100)
    assert low == pytest.approx(0.4038, abs=0.001)
    assert high == pytest.approx(0.5962, abs=0.001)


def test_wilson_stays_inside_zero_and_one_at_the_edges():
    assert sc.wilson(0, 40)[0] == 0.0
    assert sc.wilson(40, 40)[1] == 1.0


def test_wilson_rejects_impossible_counts():
    for k, n in ((5, 0), (-1, 10), (11, 10)):
        with pytest.raises(ValueError):
            sc.wilson(k, n)


def test_newcombe_is_zero_when_the_two_years_agree():
    result = sc.newcombe(300, 1000, 300, 1000)
    assert result["change"] == 0
    assert result["distinguishable"] is False
    assert result["low"] < 0 < result["high"]


def test_newcombe_flags_a_real_change():
    result = sc.newcombe(200, 1000, 260, 1000)
    assert result["change"] == pytest.approx(0.06)
    assert result["distinguishable"] is True
    assert result["low"] > 0


def test_newcombe_calls_a_small_shift_noise():
    result = sc.newcombe(1000, 5000, 1010, 5000)
    assert result["change"] == pytest.approx(0.002)
    assert result["distinguishable"] is False


def test_interval_brackets_the_change():
    result = sc.newcombe(230, 1000, 180, 1000)
    assert result["low"] < result["change"] < result["high"]
    assert result["change"] == pytest.approx(-0.05)
    assert result["distinguishable"] is True  # the change is negative and clear


def test_counts_reads_one_year_and_can_filter_a_group(tmp_path):
    write_year(tmp_path, 2021, [(1, 1), (2, 1), (3, 2), (3, 2)])
    assert sc.counts(tmp_path / "collision_2021.csv") == (4, 2)
    assert sc.counts(tmp_path / "collision_2021.csv", "urban_or_rural_area", 2) == (2, 0)


def test_yearly_pairs_and_group_pairs_from_small_files(tmp_path):
    write_year(tmp_path, 2021, [(3, 1)] * 900 + [(2, 1)] * 100 + [(3, 2)] * 100)
    write_year(tmp_path, 2022, [(3, 1)] * 800 + [(2, 1)] * 200 + [(3, 2)] * 100)
    table = sc.yearly_pairs(tmp_path, (2021, 2022))
    assert list(table["group"]) == ["All reported collisions"]
    assert table.loc[0, "collisions_before"] == 1100
    assert bool(table.loc[0, "distinguishable"]) is True
    grouped = sc.group_pairs(tmp_path, (2021, 2022))
    assert list(grouped["group"]) == ["Urban", "Rural"]
    assert bool(grouped.loc[1, "distinguishable"]) is False  # no rural change in the fixture
    assert sc.summary(table)["comparisons"] == 1


@pytest.mark.skipif(not (DATA / "collision_2021.csv").exists(),
                    reason="DfT collision files are downloaded on first run")
def test_real_collision_files_give_the_published_numbers():
    table = sc.yearly_pairs(DATA)
    first = table.iloc[0]
    assert first["collisions_before"] == 101087 and first["collisions_after"] == 106004
    assert first["change"] == pytest.approx(0.0101, abs=0.0001)
    assert bool(first["distinguishable"]) is True
    grouped = sc.group_pairs(DATA)
    rural = grouped[(grouped["group"] == "Rural") & (grouped["after"] == 2023)].iloc[0]
    assert bool(rural["distinguishable"]) is False
    assert sc.summary(pd.concat([table, grouped], ignore_index=True))["distinguishable"] == 5
