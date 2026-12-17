"""Проверка исходных данных перед моделированием."""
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
    for threshold, step in cfg.STEP_S_BY_THRESHOLD_KM.items():
        print(f"Порог {threshold} км, шаг {step:g} с")


if __name__ == "__main__":
    main()
