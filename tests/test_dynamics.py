from functools import partial
from math import pi, sqrt

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.integrate import solve_ivp

import config as cfg
from dynamics import (
    central_gravity, equations_of_motion, j2_acceleration, thrust_acceleration,
)

R = cfg.EARTH_RADIUS_KM + cfg.INITIAL_ALTITUDE_KM
V = sqrt(cfg.MU_KM3_S2 / R)


def test_central_gravity():
    assert_allclose(central_gravity([0, -R, 0]), [0, cfg.MU_KM3_S2 / R**2, 0])


def test_j2_equator_and_pole():
    scale = cfg.DELTA_KM5_S2 / R**4
    assert_allclose(j2_acceleration([R, 0, 0]), [-scale, 0, 0])
    assert_allclose(j2_acceleration([0, 0, R]), [0, 0, 2 * scale])


def test_j2_inclined():
    # z/r = 3/5, поэтому q = 1.8.
    expected = cfg.DELTA_KM5_S2 / R**4 * np.array([0, -0.64, -0.72])
    assert_allclose(j2_acceleration([0, -0.8 * R, 0.6 * R]), expected)


@pytest.mark.parametrize("factor", [1, 10])
def test_thrust(factor):
    assert_allclose(thrust_acceleration([3 * factor, 0, -4 * factor]),
                    7.2e-8 * np.array([0.6, 0, -0.8]))


def test_full_derivative():
    result = equations_of_motion(0, [R, 0, 0, 0, V, 0])
    radial = -cfg.MU_KM3_S2 / R**2 - cfg.DELTA_KM5_S2 / R**4
    assert_allclose(result, [0, V, 0, radial, 7.2e-8, 0])


def test_switches():
    result = equations_of_motion(0, [0, 0, 0, 0, V, 0], gravity=False, j2=False)
    assert_allclose(result, [0, V, 0, 0, 7.2e-8, 0])
    result = equations_of_motion(0, [R, 0, 0, 0, 0, 0], gravity=False, thrust=False)
    assert_allclose(result[3:], j2_acceleration([R, 0, 0]))


@pytest.mark.parametrize("state", [
    [0, 0, 0, 1, 0, 0], [R, 0, 0, 0, 0, 0], [R, V], [R, 0, 0, 0, np.nan, 0],
])
def test_invalid_state(state):
    with pytest.raises(ValueError):
        equations_of_motion(0, state)


def test_two_body_circular_orbit():
    period = 2 * pi * R / V
    initial = [R, 0, 0, 0, V, 0]
    solution = solve_ivp(partial(equations_of_motion, j2=False, thrust=False),
                         (0, period), initial, method="DOP853",
                         rtol=1e-12, atol=1e-13)
    assert solution.success
    assert_allclose(solution.y[:3, -1], initial[:3], atol=1e-6, rtol=0)
    assert_allclose(solution.y[3:, -1], initial[3:], atol=1e-9, rtol=0)
