"""Параметры целевого аппарата. Единицы движения — км и с."""
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CATALOG_PATH = ROOT / "data" / "starlink.csv"
RESULTS_DIR = ROOT / "results"

# Из «Задача Starlink.odt». Коэффициент δ уже включает 3/2, μ и R².
MU_KM3_S2 = 398600.4415
DELTA_KM5_S2 = 26332692207.2
EARTH_RADIUS_KM = 6378.0  # Приближение из «Задание.odt».
J2 = 2 * DELTA_KM5_S2 / (3 * MU_KM3_S2 * EARTH_RADIUS_KM**2)

MASS_KG = 250.0
THRUST_N = 18e-3
THRUST_ACCEL_KM_S2 = THRUST_N / MASS_KG / 1000
INITIAL_ALTITUDE_KM = 400.0
TARGET_ALTITUDE_KM = 500.0

# Пример запуска, эти параметры в условии не зафиксированы.
START_UTC = datetime(2026, 12, 15, 12, tzinfo=UTC)
INCLINATION_DEG = 53.0
RAAN_DEG = 0.0
ARGUMENT_OF_LATITUDE_DEG = 0.0

# Порог (км) → начальный шаг проверки расстояния (с).
# Для проверки сходимости каждый шаг делится пополам.
STEP_S_BY_THRESHOLD_KM = {200: 2.5, 100: 1.25, 25: 0.3}

# Интегрирование подъёма. Шаг сохранения не ограничивает шаг DOP853.
INTEGRATION_RTOL = 1e-11
INTEGRATION_ATOL = 1e-13
MAX_DURATION_S = 12 * 86400
OUTPUT_STEP_S = 10.0
MAX_FINAL_ECCENTRICITY = 0.003
