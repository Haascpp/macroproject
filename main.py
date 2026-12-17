"""Расчёт и сохранение траектории целевого аппарата."""
from datetime import timedelta

from integrator import integrate_ascent, final_mean_axis_km
import config as cfg
from orbital import initial_state, orbital_parameters


def main():
    if not cfg.CATALOG_PATH.is_file():
        raise SystemExit(f"Каталог не найден — {cfg.CATALOG_PATH}")
    print(f"Каталог — {cfg.CATALOG_PATH.name}")
    print(f"Тестовый старт — {cfg.START_UTC.isoformat()}")
    print(f"Подъём с {cfg.INITIAL_ALTITUDE_KM:g} до {cfg.TARGET_ALTITUDE_KM:g} км")
    print(f"Ускорение двигателя — {cfg.THRUST_ACCEL_KM_S2:g} км/с²")
    state = initial_state()
    orbit = orbital_parameters(state)
    print(f"Начальное положение, км — {state[:3]}")
    print(f"Начальная скорость, км/с — {state[3:]} (модуль {orbit.speed_km_s:.6f})")
    print(f"Высота {orbit.altitude_km:.3f} км, наклонение {orbit.inclination_deg:.3f}°")
    print(f"Большая полуось {orbit.semi_major_axis_km:.3f} км, e = {orbit.eccentricity:.10f}")
    print(f"Высоты перигея и апогея — {orbit.perigee_altitude_km:.3f} и "
          f"{orbit.apogee_altitude_km:.3f} км")
    print(f"Период обращения — {orbit.period_s / 60:.3f} мин")
    print(f"Удельная энергия — {orbit.specific_energy_km2_s2:.6f} км²/с²")
    trajectory = integrate_ascent()
    end = trajectory.start_utc + timedelta(seconds=trajectory.duration_s)
    final = orbital_parameters(trajectory.states[-1])
    mean_height = final_mean_axis_km(trajectory) - cfg.EARTH_RADIUS_KM
    print(f"Длительность подъёма — {trajectory.duration_s:.3f} с "
          f"({trajectory.duration_s / 86400:.5f} суток)")
    print(f"Конец подъёма — {end.isoformat(timespec='milliseconds')}")
    print(f"Средняя полуось за виток минус радиус Земли — {mean_height:.4f} км")
    print(f"Конечная высота {final.altitude_km:.3f} км, e = {final.eccentricity:.7f}")
    print(f"Конечные высоты перигея и апогея — {final.perigee_altitude_km:.3f} и "
          f"{final.apogee_altitude_km:.3f} км")
    cfg.RESULTS_DIR.mkdir(exist_ok=True)
    path = cfg.RESULTS_DIR / "trajectory.npz"
    trajectory.save(path)
    print(f"Траектория сохранена в {path}")
    for threshold, step in cfg.STEP_S_BY_THRESHOLD_KM.items():
        print(f"Порог {threshold} км, шаг {step:g} с")


if __name__ == "__main__":
    main()
