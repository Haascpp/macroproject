import numpy as np
import pytest

from catalog import load_catalog
from encounters import Counter, scan, time_blocks
from integrator import Trajectory
from propagator import Propagator
import config as cfg


@pytest.mark.parametrize("threshold,count,hits", [(200, 1, 7), (100, 2, 4), (25, 0, 0)])
def test_assignment_example(threshold, count, hits):
    counter = Counter([12345], threshold)
    d = [120, 90, 60, 90, 110, 80, 130]
    for i, x in enumerate(d):
        counter.update([i], [[x]])
    assert counter.counts[0] == count
    assert counter.hits[0] == hits
    assert sum(e.samples for e in counter.episodes) == hits
    if threshold == 100:
        assert [e.closest_s for e in counter.episodes] == [2, 5]
    if threshold == 200:
        assert counter.episodes[0].open_start and counter.episodes[0].open_end


def test_edges_and_gaps():
    c = Counter([101, 102], 25)
    c.update([0, 1], [[25, np.nan], [26, np.nan]])
    c.update([2, 3, 4], [[12, 30, 25], [25, 25, 26]])
    assert list(c.counts) == [2, 1]
    assert list(c.hits) == [3, 2]
    assert list(c.missing) == [1, 1]
    a, b, d = c.episodes
    assert a.uncertain and a.open_start and not a.open_end
    assert a.closest_s == 2 and a.min_km == 12 and a.samples == 2
    assert not b.uncertain and b.open_end
    assert d.uncertain and d.closest_s == 2


def test_repeated_boundary_rejected():
    c = Counter([1], 100)
    c.update([0, 1], [[1, 2]])
    with pytest.raises(ValueError):
        c.update([1, 2], [[2, 3]])


@pytest.mark.parametrize("end,step,expected", [(1, .3, [0,.3,.6,.9,1]),
                                              (.9,.3,[0,.3,.6,.9]), (.1, 1, [0,.1])])
def test_time_grid(end, step, expected):
    grid = np.concatenate(list(time_blocks(end, step, 2)))
    np.testing.assert_allclose(grid, expected)
    assert grid[-1] == end


def test_real_trajectory_with_small_blocks():
    # Небольшой воспроизводимый фрагмент без зависимости от results/trajectory.npz.
    from scipy.integrate import solve_ivp
    from dynamics import equations_of_motion
    from orbital import initial_state

    t = np.arange(0, 451, 2.5)
    y = solve_ivp(equations_of_motion, (0, 450), initial_state(), t_eval=t,
                  method="DOP853", rtol=1e-11, atol=1e-13)
    track = Trajectory(t, y.y.T, cfg.START_UTC)
    df = load_catalog()
    subset = df[df.NORAD_CAT_ID.isin([44714, 48310, 100102])]
    stats, events = scan(subset, track, 450, 200, 2.5, batch_size=2, block_size=4)
    predicted = Propagator(subset).predict(track.start_utc, t)
    inside = np.linalg.norm(predicted.positions - track.states[:, :3], axis=2) <= 200
    starts = inside & ~np.pad(inside[:, :-1], ((0, 0), (1, 0)))
    np.testing.assert_array_equal(stats.episodes, starts.sum(axis=1))
    np.testing.assert_array_equal(stats.samples, inside.sum(axis=1))
    assert len(events) > 0
    assert events.samples.sum() == stats.samples.sum()
