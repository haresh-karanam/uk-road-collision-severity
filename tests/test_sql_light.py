"""Check that the light comparison uses the intended denominators."""
import sqlite3
from contextlib import closing

import pytest

import sqlstore


@pytest.fixture
def db():
    with closing(sqlite3.connect(':memory:')) as con:
        con.execute('CREATE TABLE collisions(speed_limit INTEGER, light_conditions TEXT, ksi INTEGER)')
        yield con


def test_unknown_conditions_do_not_change_either_share(db):
    rows = ([(30, '1', 0)] * 160 + [(30, '1', 1)] * 40 +
            [(30, '4', 0)] * 120 + [(30, '5', 1)] * 20 +
            [(30, '6', 1)] * 20 + [(30, '7', 1)] * 40 +
            [(30, '-1', 1), (30, None, 1), (30, '99', 1)] * 100)
    db.executemany('INSERT INTO collisions VALUES (?, ?, ?)', rows)
    result = sqlstore.run(db, 'dark_vs_daylight_by_limit').iloc[0]
    assert (result.daylight_n, result.dark_n, result.unknown_light_n) == (200, 200, 300)
    assert (result.pct_ksi_daylight, result.pct_ksi_dark, result.dark_minus_daylight_pp) == (20, 40, 20)


def test_each_side_needs_200_known_collisions(db):
    rows = ([(20, '1', 0)] * 300 + [(20, '4', 1)] * 199 + [(20, '-1', 1)] * 600 +
            [(30, '4', 1)] * 900 + [(30, '1', 0)] * 199 +
            [(40, '1', 0), (40, '6', 0)] * 200)
    db.executemany('INSERT INTO collisions VALUES (?, ?, ?)', rows)
    result = sqlstore.run(db, 'dark_vs_daylight_by_limit')
    assert result.speed_limit.tolist() == [40]
    assert result.dark_minus_daylight_pp.tolist() == [0.0]
