import numpy as np
import pytest

from orbital import orbital_parameters
from validation import experiments, series
from visualization import orbit_scene


@pytest.fixture(scope="module")
def runs():
    return experiments()


def test_conservation(runs):
    metrics = runs[-1]
    assert metrics["central_max_height_change_m"] < 0.001
    for name in ("central_energy", "central_momentum", "j2_energy", "j2_hz"):
        assert metrics[name + "_relative_drift"] < 1e-9


def test_precession(runs):
    metrics = runs[-1]
    assert metrics["j2_node_deg_day"] == pytest.approx(metrics["j2_first_order_deg_day"], rel=.01)


def test_ascent_balance_and_convergence(runs):
    metrics = runs[-1]
    assert metrics["energy_gain_km2_s2"] > 0
    assert metrics["work_relative_residual"] < 1e-6
    assert metrics["max_position_difference_m"] < 1
    assert metrics["duration_difference_s"] < .01


def test_vectorized_elements(runs):
    states = runs[2].states[::10000]
    data = series(states)
    elements = [orbital_parameters(s) for s in states]
    for key, field in [("altitude", "altitude_km"), ("axis", "semi_major_axis_km"),
                       ("ecc", "eccentricity"), ("speed", "speed_km_s"),
                       ("apogee", "apogee_altitude_km"), ("perigee", "perigee_altitude_km")]:
        np.testing.assert_allclose(data[key], [getattr(e, field) for e in elements], atol=1e-10)


def test_scene_contains_whole_track(runs):
    ascent = runs[2]
    scene = orbit_scene(ascent)
    assert len(scene.data) == 5
    assert scene.data[-1].visible == "legendonly"
    np.testing.assert_allclose(scene.data[-1].x, ascent.states[:, 0])
