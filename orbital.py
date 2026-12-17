"""Начальное состояние и оскулирующие элементы в центральном поле Земли."""
from dataclasses import dataclass
from math import atan2, cos, degrees, hypot, isfinite, pi, radians, sin, sqrt

import numpy as np

import config as cfg


@dataclass(frozen=True)
class OrbitalParameters:
    altitude_km: float
    speed_km_s: float
    semi_major_axis_km: float
    eccentricity: float
    inclination_deg: float
    perigee_altitude_km: float
    apogee_altitude_km: float
    period_s: float
    specific_energy_km2_s2: float


def initial_state(
    *,
    altitude_km=cfg.INITIAL_ALTITUDE_KM,
    inclination_deg=cfg.INCLINATION_DEG,
    raan_deg=cfg.RAAN_DEG,
    argument_of_latitude_deg=cfg.ARGUMENT_OF_LATITUDE_DEG,
):
    """Вернуть [x, y, z, vx, vy, vz] для круговой орбиты, км и км/с."""
    if not all(map(isfinite, (altitude_km, inclination_deg, raan_deg,
                              argument_of_latitude_deg))):
        raise ValueError("Параметры орбиты должны быть конечными")
    if altitude_km < 0 or not 0 <= inclination_deg <= 180:
        raise ValueError("Высота должна быть неотрицательной, наклонение от 0 до 180°")

    radius = cfg.EARTH_RADIUS_KM + altitude_km
    speed = sqrt(cfg.MU_KM3_S2 / radius)
    i, node, u = map(radians, (inclination_deg, raan_deg, argument_of_latitude_deg))
    # Ортонормированный базис в плоскости орбиты, начало отсчёта — восходящий узел.
    p = np.array([cos(node), sin(node), 0.0])
    q = np.array([-sin(node) * cos(i), cos(node) * cos(i), sin(i)])
    position = radius * (cos(u) * p + sin(u) * q)
    velocity = speed * (-sin(u) * p + cos(u) * q)
    return np.concatenate((position, velocity))


def orbital_parameters(state):
    """Мгновенные параметры связанной нерадиальной орбиты без вклада J₂ в энергию."""
    state = np.asarray(state, dtype=float)
    if state.shape != (6,) or not np.isfinite(state).all():
        raise ValueError("Ожидается вектор из шести конечных чисел")
    r, v = state[:3], state[3:]
    radius, speed = hypot(*r), hypot(*v)
    if radius == 0:
        raise ValueError("Радиус не может быть нулевым")
    mu = cfg.MU_KM3_S2
    energy = speed**2 / 2 - mu / radius
    h = np.cross(r, v)
    if energy >= 0 or hypot(*h) == 0:
        raise ValueError("Требуется замкнутая орбита с ненулевым моментом импульса")

    a = -mu / (2 * energy)
    # Векторная формула сохраняет точность при почти круговой орбите.
    e = hypot(*(np.cross(v, h) / mu - r / radius))
    return OrbitalParameters(
        altitude_km=radius - cfg.EARTH_RADIUS_KM,
        speed_km_s=speed,
        semi_major_axis_km=a,
        eccentricity=e,
        inclination_deg=degrees(atan2(hypot(h[0], h[1]), h[2])),
        perigee_altitude_km=a * (1 - e) - cfg.EARTH_RADIUS_KM,
        apogee_altitude_km=a * (1 + e) - cfg.EARTH_RADIUS_KM,
        period_s=2 * pi * sqrt(a**3 / mu),
        specific_energy_km2_s2=energy,
    )
