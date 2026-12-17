from dataclasses import asdict

import numpy as np
import pytest
from scipy.integrate import solve_ivp

import config as cfg
from catalog import load_catalog
from dynamics import equations_of_motion
from encounters import Counter
from integrator import Trajectory
from optimization import candidates, prepare, scan_one, selected_grid
from orbital import initial_state
from propagator import Propagator


def test_crossing_between_distant_endpoints():
    times = np.arange(4) * 180.
    xyz = np.array([[-900, 0, 0], [900, 0, 0], [900, 0, 0], [900, 0, 0]])
    left, right = candidates(times, xyz, np.array([0, 0, 0, 1], bool), 25)
    np.testing.assert_array_equal(left, [0, 360])
    np.testing.assert_array_equal(right, [180, 540])


def test_curvature_margin():
    left, _ = candidates(np.array([0., 180.]), np.array([[0, 120, 0], [0, 120, 0]]),
                         np.zeros(2, bool), 25)
    assert len(left) == 1


@pytest.mark.parametrize("step", [2.5, 1.25, .3, .15])
def test_compressed_grid(step):
    end = 905.123
    left, right = np.array([180., 360., 720.]), np.array([360., 540., 900.])
    t, use = selected_grid(left, right, 0, end, end, step)
    assert t[0] == 0 and t[-1] == end and np.all(np.diff(t) > 0)
    assert not use[0] and use[-1]
    direct = np.arange(int(np.ceil(end / step))) * step
    selected = ((direct >= 180) & (direct <= 540)) | ((direct >= 720) & (direct <= 900))
    assert np.isin(direct[selected], t[use]).all()
    assert np.any(~use & (t > 540) & (t < 720))


def test_agreement_with_direct_scan():
    seconds = 1200.25
    nodes = np.r_[np.arange(0, seconds, 10), seconds]
    sol = solve_ivp(equations_of_motion, (0, seconds), initial_state(), t_eval=nodes,
                    method="DOP853", rtol=1e-11, atol=1e-13)
    track = Trajectory(nodes, sol.y.T)
    df = load_catalog()
    df = df[df.NORAD_CAT_ID.isin([44714, 48310, 100102])]
    settings = cfg.STEP_S_BY_THRESHOLD_KM
    context = prepare(track, seconds, settings)
    predicted = [scan_one(row, *context) for row in df.to_dict("records")]
    for threshold, step in settings.items():
        t = np.r_[np.arange(0, seconds, step), seconds]
        block = Propagator(df).predict(track.start_utc, t)
        distances = np.linalg.norm(block.positions - track.state_at(t)[:, :3], axis=2)
        for i, row in enumerate(predicted):
            ref = Counter([block.norad[i]], threshold)
            ref.update(t, distances[i:i+1])
            actual = row[str(threshold)]
            assert actual["events"] == [asdict(event) for event in ref.episodes]
            assert actual["missing"] == ref.missing[0]
            assert actual["samples"] == ref.hits[0]
