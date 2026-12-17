"""Движение целевого аппарата в инерциальной системе. Единицы — км и с."""
from math import hypot

import numpy as np

import config as cfg


def _radius(position):
    x, y, z = position
    radius = hypot(x, y, z)
    if radius == 0:
        raise ValueError("В центре Земли гравитационное ускорение не определено")
    return radius


def central_gravity(position):
    """Центральное ускорение Земли в км/с²."""
    r = _radius(position)
    return (-cfg.MU_KM3_S2 / r**3) * np.asarray(position)


def j2_acceleration(position):
    """Поправка на сжатие Земли. Ось z совпадает с осью вращения."""
    x, y, z = position
    r = _radius(position)
    q = 5 * (z / r)**2
    # δ = 3 J₂ μ R² / 2 уже содержит все размерные множители.
    return (cfg.DELTA_KM5_S2 / r**5) * np.array(
        [x * (q - 1), y * (q - 1), z * (q - 3)]
    )


def thrust_acceleration(velocity):
    """Ускорение постоянной величины вдоль мгновенной скорости."""
    vx, vy, vz = velocity
    speed = hypot(vx, vy, vz)
    if speed == 0:
        raise ValueError("При нулевой скорости направление тяги не определено")
    return (cfg.THRUST_ACCEL_KM_S2 / speed) * np.asarray(velocity)


def equations_of_motion(t, state, *, gravity=True, j2=True, thrust=True):
    """Правая часть для solve_ivp. t в секундах, состояние (x, y, z, vx, vy, vz).

    Силы явно от времени не зависят. Каждый вклад можно отключить отдельно.
    """
    state = np.asarray(state, dtype=float)
    if state.shape != (6,) or not np.isfinite(state).all():
        raise ValueError("Состояние должно содержать шесть конечных чисел")
    position, velocity = state[:3], state[3:]
    derivative = np.zeros(6)
    derivative[:3] = velocity
    if gravity:
        derivative[3:] += central_gravity(position)
    if j2:
        derivative[3:] += j2_acceleration(position)
    if thrust:
        derivative[3:] += thrust_acceleration(velocity)
    return derivative
