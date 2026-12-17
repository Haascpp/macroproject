import csv
from datetime import UTC, datetime, timedelta, timezone

import numpy as np
import pytest
from sgp4 import omm
from sgp4.api import Satrec, jday

import config as cfg
from catalog import load_catalog
from integrator import Trajectory
from propagator import Propagator, julian_dates, synchronized_blocks


@pytest.fixture(scope="module")
def catalog():
    return load_catalog()


def test_utc_rollover():
    start = datetime(2026, 12, 16, 2, 59, 59, 750000, timezone(timedelta(hours=3)))
    jd, fr = julian_dates(start, [0, .5, 86400.5])
    day, fraction = jday(2026, 12, 16, 0, 0, .25)
    np.testing.assert_array_equal(jd, [day-1, day, day+1])
    np.testing.assert_allclose(fr[1:], fraction, atol=1e-15, rtol=0)


@pytest.mark.parametrize("times", [[], [[0]], [np.nan]])
def test_bad_times(times):
    with pytest.raises(ValueError):
        julian_dates(cfg.START_UTC, times)


def test_missing_timezone():
    with pytest.raises(ValueError):
        julian_dates(datetime(2026, 12, 15), 0)


def test_raw_omm_at_absolute_time(catalog):
    # Оригинальная строка CSV и абсолютное время без обращения к julian_dates.
    with cfg.CATALOG_PATH.open(encoding="utf-8-sig") as file:
        raw = next(csv.DictReader(file))
    sat = Satrec()
    omm.initialize(sat, raw)
    code, r, v = sat.sgp4(*jday(2026, 12, 15, 12, 10, .125))
    block = Propagator(catalog.iloc[:1]).predict(datetime(2026, 12, 15, 12, tzinfo=UTC), 600.125)
    assert block.errors[0, 0] == code == 0
    np.testing.assert_allclose(block.positions[0, 0], r, atol=1e-8, rtol=0)
    np.testing.assert_allclose(block.velocities[0, 0], v, atol=1e-10, rtol=0)
    assert 6500 < np.linalg.norm(r) < 7200
    assert 7 < np.linalg.norm(v) < 8


def test_synchronized_blocks(catalog):
    subset = catalog.iloc[[0, -1, 1]]
    track = Trajectory([0, 10], np.arange(12).reshape(2, 6), cfg.START_UTC + timedelta(hours=2))
    t = [0, 5, 10]
    chunks = list(synchronized_blocks(subset, track, t, batch_size=2))
    assert len(chunks) == 2
    for target, part in chunks:
        np.testing.assert_array_equal(target, track.state_at(t)[:, :3])
        assert part.start_utc == track.start_utc
    full = Propagator(subset).predict(track.start_utc, t)
    assert full.positions.shape == (3, 3, 3)
    np.testing.assert_array_equal(np.concatenate([p.positions for _, p in chunks]), full.positions)
    np.testing.assert_array_equal(full.norad, subset.NORAD_CAT_ID)


def test_error_mask_and_six_digits(catalog):
    subset = catalog[catalog.NORAD_CAT_ID.isin([44714, 100102])]
    end = datetime(2026, 12, 25, 2, tzinfo=UTC)
    block = Propagator(subset).predict(end, 0)
    bad = block.errors != 0
    assert bad.sum() == 1
    assert np.isnan(block.positions[bad]).all() and np.isnan(block.velocities[bad]).all()
    assert np.isfinite(block.positions[~bad]).all()
    [(norad, utc, code)] = block.error_rows()
    assert norad == 100102 and utc == end.isoformat() and code in (1, 6)
