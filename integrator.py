"""Подъём с тягой и интерполяция траектории в секундах от старта."""
from datetime import datetime

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

import config as cfg
from dynamics import equations_of_motion
from orbital import initial_state, orbital_parameters


class Trajectory:
    """Состояния в узлах имеют форму (N, 6). Время отсчитывается от start_utc."""

    def __init__(self, times, states, start_utc=cfg.START_UTC):
        self.times = np.asarray(times, dtype=float)
        self.states = np.asarray(states, dtype=float)
        if self.states.shape != (self.times.size, 6) or self.times[0] != 0:
            raise ValueError("Нужны шесть компонент в каждом узле и начало в t=0")
        self.start_utc = start_utc
        self.duration_s = float(self.times[-1])
        self._spline = CubicSpline(self.times, self.states, extrapolate=False)

    def state_at(self, t):
        """Скаляр даёт (6,), массив времён — (..., 6)."""
        t = np.asarray(t, dtype=float)
        if not np.all((0 <= t) & (t <= self.duration_s)):
            raise ValueError("Время вне интервала траектории")
        return self._spline(t)

    def save(self, path):
        np.savez_compressed(path, times=self.times, states=self.states,
                            start_utc=self.start_utc.isoformat())

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            return cls(data["times"], data["states"],
                       datetime.fromisoformat(data["start_utc"].item()))


def _averaging_functions(times, states):
    """Начало предыдущего витка и интеграл большой полуоси по времени."""
    r, v = states[:, :3], states[:, 3:]
    radius = np.linalg.norm(r, axis=1)
    a = 1 / (2 / radius - np.sum(v * v, axis=1) / cfg.MU_KM3_S2)
    # Угловой путь радиус-вектора. Работает и для экваториальных орбит.
    omega = np.linalg.norm(np.cross(r, v), axis=1) / radius**2
    angle = CubicSpline(times, omega).antiderivative()
    angles = angle(times)
    if angles[-1] < 2 * np.pi:
        raise RuntimeError("За заданное время аппарат не завершил один виток")
    time_at_angle = CubicSpline(angles, times)
    integral = CubicSpline(times, a).antiderivative()

    def mean_axis(t):
        start = time_at_angle(angle(t) - 2 * np.pi)
        return (integral(t) - integral(start)) / (t - start)

    return float(time_at_angle(2 * np.pi)), mean_axis


def final_mean_axis_km(trajectory):
    """Средняя большая полуось за последний полный оборот."""
    _, mean_axis = _averaging_functions(trajectory.times, trajectory.states)
    return float(mean_axis(trajectory.duration_s))


def integrate_ascent(*, rtol=cfg.INTEGRATION_RTOL, atol=cfg.INTEGRATION_ATOL,
                     max_duration_s=cfg.MAX_DURATION_S, step_s=cfg.OUTPUT_STEP_S):
    """Найти первое достижение целевой средней полуоси за предыдущий виток."""
    if not (0 < step_s < max_duration_s):
        raise ValueError("Шаг записи должен быть положительным и меньше интервала")
    solution = solve_ivp(equations_of_motion, (0, max_duration_s), initial_state(),
                         method="DOP853", dense_output=True, rtol=rtol, atol=atol)
    if not solution.success:
        raise RuntimeError(solution.message)
    times = np.append(np.arange(0, max_duration_s, step_s), max_duration_s)
    states = solution.sol(times).T
    first, mean_axis = _averaging_functions(times, states)
    target = cfg.EARTH_RADIUS_KM + cfg.TARGET_ALTITUDE_KM
    grid = np.r_[first, times[times > first]]
    hits = np.flatnonzero(mean_axis(grid) >= target)
    if not hits.size:
        raise RuntimeError("Цель не достигнута за отведённое время. Увеличьте MAX_DURATION_S")
    k = hits[0]
    if k == 0:
        raise ValueError("Целевая полуось достигнута уже на первом витке")
    end = brentq(lambda t: mean_axis(t) - target, grid[k - 1], grid[k], xtol=1e-6)
    final = solution.sol(end)
    if orbital_parameters(final).eccentricity > cfg.MAX_FINAL_ECCENTRICITY:
        raise RuntimeError("При достижении целевой полуоси превышен допуск по эксцентриситету")
    n = np.searchsorted(times, end)
    return Trajectory(np.r_[times[:n], end], np.vstack((states[:n], final)))
