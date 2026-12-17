import numpy as np
import pytest
from scipy.integrate import solve_ivp

import config as cfg
from dynamics import equations_of_motion
from integrator import Trajectory, final_mean_axis_km, integrate_ascent
from orbital import initial_state, orbital_parameters


@pytest.fixture(scope="module")
def trajectory():
    return integrate_ascent()


def test_ascent(trajectory):
    np.testing.assert_allclose(trajectory.state_at(0), initial_state())
    assert np.all(np.diff(trajectory.times) > 0)
    assert 8 * 86400 < trajectory.duration_s < 11 * 86400
    mean = final_mean_axis_km(trajectory)
    assert abs(mean - cfg.EARTH_RADIUS_KM - cfg.TARGET_ALTITUDE_KM) < 1e-5
    final = orbital_parameters(trajectory.state_at(trajectory.duration_s))
    assert final.eccentricity <= cfg.MAX_FINAL_ECCENTRICITY


def test_interpolation(trajectory):
    t = np.array([3.5, 245.9, 5007.2])
    ref = solve_ivp(equations_of_motion, (0, t[-1]), initial_state(), t_eval=t,
                    method="DOP853", rtol=1e-13, atol=1e-15)
    np.testing.assert_allclose(trajectory.state_at(t), ref.y.T, rtol=0, atol=1e-5)


def test_archive(trajectory, tmp_path):
    path = tmp_path / "test.npz"
    trajectory.save(path)
    restored = Trajectory.load(path)
    assert restored.start_utc == trajectory.start_utc
    assert restored.duration_s == trajectory.duration_s
    t = [0, 12345.6, trajectory.duration_s]
    np.testing.assert_array_equal(restored.state_at(t), trajectory.state_at(t))


def test_no_extrapolation(trajectory):
    for t in [-1, trajectory.duration_s + 0.1, np.nan]:
        with pytest.raises(ValueError):
            trajectory.state_at(t)


def test_short_horizon():
    with pytest.raises(RuntimeError, match="не завершил"):
        integrate_ascent(max_duration_s=100)
    with pytest.raises(RuntimeError, match="не достигнута"):
        integrate_ascent(max_duration_s=7000)
