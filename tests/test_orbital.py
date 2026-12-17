from math import pi, sqrt

import numpy as np
import pytest

import config as cfg
from orbital import initial_state, orbital_parameters


@pytest.mark.parametrize("inc", [0, 53, 90, 123, 180])
def test_circular_orbit(inc):
    state = initial_state(altitude_km=450, inclination_deg=inc, raan_deg=37,
                          argument_of_latitude_deg=217)
    radius = cfg.EARTH_RADIUS_KM + 450
    speed = sqrt(cfg.MU_KM3_S2 / radius)
    assert abs(state[:3] @ state[3:]) < 1e-10
    orbit = orbital_parameters(state)
    assert orbit.speed_km_s == pytest.approx(speed)
    assert orbit.altitude_km == pytest.approx(450)
    assert orbit.semi_major_axis_km == pytest.approx(radius)
    assert orbit.eccentricity < 1e-14
    assert orbit.inclination_deg == pytest.approx(inc)
    assert orbit.perigee_altitude_km == pytest.approx(450)
    assert orbit.apogee_altitude_km == pytest.approx(450)
    assert orbit.period_s == pytest.approx(2 * pi * radius / speed)
    assert orbit.specific_energy_km2_s2 == pytest.approx(-speed**2 / 2)


def test_polar_quarter_turn():
    state = initial_state(altitude_km=400, inclination_deg=90, raan_deg=90,
                          argument_of_latitude_deg=90)
    radius = cfg.EARTH_RADIUS_KM + 400
    np.testing.assert_allclose(state, [0, 0, radius, 0, -sqrt(cfg.MU_KM3_S2 / radius), 0],
                               atol=1e-11)


def test_ellipse_away_from_apsides():
    # Истинная аномалия 90°, скорость имеет радиальную и поперечную компоненты.
    a, e = 8000, 0.1
    p = a * (1 - e**2)
    vt = sqrt(cfg.MU_KM3_S2 / p)
    orbit = orbital_parameters([0, p, 0, -vt, e * vt, 0])
    assert orbit.eccentricity == pytest.approx(e)
    assert orbit.semi_major_axis_km == pytest.approx(a)
    assert orbit.perigee_altitude_km == pytest.approx(7200 - cfg.EARTH_RADIUS_KM)
    assert orbit.apogee_altitude_km == pytest.approx(8800 - cfg.EARTH_RADIUS_KM)


@pytest.mark.parametrize("state", [
    [0, 0, 0, 0, 1, 0], [7000, 0, 0, 1, 0, 0], [7000, 0, 0, 0, 12, 0],
    [1, 2], [7000, 0, 0, 0, np.nan, 0],
])
def test_invalid_or_unbound_state(state):
    with pytest.raises(ValueError):
        orbital_parameters(state)


@pytest.mark.parametrize("params", [
    {"altitude_km": -1}, {"inclination_deg": 181}, {"raan_deg": np.inf},
])
def test_invalid_initial_parameters(params):
    with pytest.raises(ValueError):
        initial_state(**params)
