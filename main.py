"""Проверка исходных данных перед моделированием."""
import config as cfg


def main():
    if not cfg.CATALOG_PATH.is_file():
        raise SystemExit(f"Каталог не найден — {cfg.CATALOG_PATH}")
    print(f"Каталог — {cfg.CATALOG_PATH.name}")
    print(f"Тестовый старт — {cfg.START_UTC.isoformat()}")
    print(f"Подъём с {cfg.INITIAL_ALTITUDE_KM:g} до {cfg.TARGET_ALTITUDE_KM:g} км")
    print(f"Ускорение двигателя — {cfg.THRUST_ACCEL_KM_S2:g} км/с²")
    for threshold, step in cfg.STEP_S_BY_THRESHOLD_KM.items():
        print(f"Порог {threshold} км, шаг {step:g} с")


if __name__ == "__main__":
    main()
