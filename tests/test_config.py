from datetime import UTC

import pytest

import config as cfg


def test_units():
    assert cfg.THRUST_ACCEL_KM_S2 == pytest.approx(7.2e-8, abs=1e-18)
    assert cfg.J2 == pytest.approx(0.001083, rel=0.001)


def test_scenario():
    assert cfg.START_UTC.tzinfo is UTC
    assert 0 < cfg.INITIAL_ALTITUDE_KM < cfg.TARGET_ALTITUDE_KM
    assert set(cfg.STEP_S_BY_THRESHOLD_KM) == {25, 100, 200}
    assert min(cfg.STEP_S_BY_THRESHOLD_KM.values()) > 0


def test_catalog():
    with cfg.CATALOG_PATH.open(encoding="utf-8-sig") as source:
        assert {"NORAD_CAT_ID", "EPOCH", "BSTAR"} <= set(source.readline().strip().split(","))
        assert source.readline().strip()
