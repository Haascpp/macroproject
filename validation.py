"""Контрольные расчёты для полей Земли и подъёма с тягой."""
from functools import partial

import numpy as np
from scipy.integrate import solve_ivp

import config as cfg
from dynamics import equations_of_motion
from integrator import Trajectory, integrate_ascent
from orbital import initial_state


def series(states):
    """Оскулирующие параметры и инварианты для массива (N, 6)."""
    r, v = states[:, :3], states[:, 3:]
    radius = np.linalg.norm(r, axis=1)
    speed = np.linalg.norm(v, axis=1)
    h = np.cross(r, v)
    mu = cfg.MU_KM3_S2
    energy = speed**2 / 2 - mu / radius
    a = -mu / (2 * energy)
    e = np.linalg.norm(np.cross(v, h) / mu - r / radius[:, None], axis=1)
    potential = cfg.DELTA_KM5_S2 / (3 * radius**3) * (3 * (r[:, 2] / radius)**2 - 1)
    node = np.degrees(np.unwrap(np.arctan2(h[:, 0], -h[:, 1])))
    return dict(altitude=radius - cfg.EARTH_RADIUS_KM, speed=speed, axis=a, ecc=e,
                perigee=a * (1 - e) - cfg.EARTH_RADIUS_KM,
                apogee=a * (1 + e) - cfg.EARTH_RADIUS_KM, energy=energy,
                total=energy + potential, momentum=h, node=node)


def coast(j2, duration=86400):
    times = np.linspace(0, duration, int(np.ceil(duration / 10)) + 1)
    solution = solve_ivp(partial(equations_of_motion, j2=j2, thrust=False),
                         (0, duration), initial_state(), method="DOP853",
                         t_eval=times, rtol=cfg.INTEGRATION_RTOL, atol=cfg.INTEGRATION_ATOL)
    if not solution.success:
        raise RuntimeError(solution.message)
    return Trajectory(times, solution.y.T)


def drift(values):
    return float(np.max(np.abs(values - values[0])) / abs(values[0]))


def diagnostics(two_body, oblate, ascent, reference):
    two, j, full = (series(track.states) for track in (two_body, oblate, ascent))
    h = two["momentum"]
    r = np.linalg.norm(two_body.states[0, :3])
    rate = (-1.5 * cfg.J2 * np.sqrt(cfg.MU_KM3_S2 / r**3)
            * (cfg.EARTH_RADIUS_KM / r)**2 * np.cos(np.radians(cfg.INCLINATION_DEG)))
    work = cfg.THRUST_ACCEL_KM_S2 * np.trapezoid(full["speed"], ascent.times)
    gain = full["total"][-1] - full["total"][0]
    end = min(ascent.duration_s, reference.duration_s)
    t = np.append(np.arange(0, end, 2.5), end)
    delta = ascent.state_at(t)[:, :3] - reference.state_at(t)[:, :3]
    return {
        "central_max_height_change_m": 1000 * np.max(abs(two["altitude"] - two["altitude"][0])),
        "central_energy_relative_drift": drift(two["energy"]),
        "central_momentum_relative_drift": np.max(np.linalg.norm(h - h[0], axis=1)) / np.linalg.norm(h[0]),
        "j2_energy_relative_drift": drift(j["total"]),
        "j2_hz_relative_drift": drift(j["momentum"][:, 2]),
        "j2_node_deg_day": np.polyfit(oblate.times / 86400, j["node"], 1)[0],
        "j2_first_order_deg_day": np.degrees(rate) * 86400,
        "work_km2_s2": work,
        "energy_gain_km2_s2": gain,
        "work_relative_residual": abs(gain - work) / work,
        "duration_difference_s": abs(ascent.duration_s - reference.duration_s),
        "max_position_difference_m": 1000 * np.max(np.linalg.norm(delta, axis=1)),
    }


def experiments():
    base = integrate_ascent()
    reference = integrate_ascent(rtol=cfg.INTEGRATION_RTOL / 10,
                                 atol=cfg.INTEGRATION_ATOL / 10,
                                 step_s=cfg.OUTPUT_STEP_S / 2)
    central, oblate = coast(False), coast(True)
    return central, oblate, base, diagnostics(central, oblate, base, reference)
