"""SGP4 в TEME. Отсчёт времени в секундах от старта целевого аппарата."""
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import numpy as np
from sgp4 import omm
from sgp4.api import Satrec, SatrecArray, WGS72, jday

from catalog import load_catalog
from integrator import Trajectory
import config as cfg


def julian_dates(start, seconds):
    """Двухчастные юлианские даты без прибавления секунд к большому числу."""
    if start.utcoffset() is None:
        raise ValueError("Для старта нужен часовой пояс")
    utc = start.astimezone(UTC)
    jd, fraction = jday(utc.year, utc.month, utc.day, utc.hour, utc.minute,
                        utc.second + utc.microsecond / 1e6)
    t = np.atleast_1d(np.asarray(seconds, dtype=float))
    if t.ndim != 1 or not t.size or not np.isfinite(t).all():
        raise ValueError("Нужен непустой одномерный массив конечных времён")
    days, remainder = np.divmod(fraction + t / 86400, 1.0)
    return jd + days, remainder


def initialize_satellite(record):
    """Создать Satrec из строки проверенного каталога без смены единиц OMM."""
    fields = dict(record)
    fields["EPOCH"] = fields["EPOCH"].tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%S.%f")
    sat = Satrec()
    omm.initialize(sat, fields, WGS72)
    if sat.satnum != fields["NORAD_CAT_ID"]:
        raise ValueError(f"Изменился номер NORAD {fields['NORAD_CAT_ID']}")
    return sat


@dataclass
class Prediction:
    start_utc: datetime
    norad: np.ndarray
    seconds: np.ndarray
    errors: np.ndarray
    positions: np.ndarray
    velocities: np.ndarray

    def error_rows(self):
        for i, j in zip(*np.nonzero(self.errors)):
            instant = self.start_utc + timedelta(seconds=float(self.seconds[j]))
            yield (self.norad[i], instant.astimezone(UTC).isoformat(), self.errors[i, j])


class Propagator:
    """Пакет спутников. Оси результата — спутник, время, компонента."""

    def __init__(self, catalog):
        if catalog.empty:
            raise ValueError("Пустой пакет спутников")
        self.norad = catalog.NORAD_CAT_ID.to_numpy(copy=True)
        self.satellites = SatrecArray([initialize_satellite(row)
                                       for row in catalog.to_dict("records")])

    def predict(self, start, seconds):
        t = np.atleast_1d(np.asarray(seconds, dtype=float))
        jd, fr = julian_dates(start, t)
        errors, positions, velocities = self.satellites.sgp4(jd, fr)
        # Даже при коде 6 библиотека может вернуть конечные координаты.
        invalid = errors != 0
        positions[invalid] = np.nan
        velocities[invalid] = np.nan
        return Prediction(start.astimezone(UTC), self.norad, t, errors, positions, velocities)


def synchronized_blocks(catalog, track, seconds, batch_size=256):
    """Позиции цели и прогнозы спутников в одни и те же моменты UTC."""
    if batch_size <= 0:
        raise ValueError("Размер пакета должен быть положительным")
    t = np.atleast_1d(np.asarray(seconds, dtype=float))
    target = track.state_at(t)[..., :3]
    for i in range(0, len(catalog), batch_size):
        batch = Propagator(catalog.iloc[i:i + batch_size])
        yield target, batch.predict(track.start_utc, t)


def main():
    import csv
    import json
    from collections import Counter

    catalog = load_catalog()
    track = Trajectory.load(cfg.RESULTS_DIR / "trajectory.npz")
    out = cfg.RESULTS_DIR / "sgp4"
    out.mkdir(parents=True, exist_ok=True)
    # Первый спутник на протяжении одного номинального периода.
    first = catalog.iloc[:1]
    period = 86400 / first.MEAN_MOTION.iloc[0]
    times = np.r_[np.arange(0, period, 10), period]
    sample = Propagator(first).predict(track.start_utc, times)
    sat = initialize_satellite(first.iloc[0])
    jd, fr = julian_dates(track.start_utc, times)
    if sample.errors.any():
        raise RuntimeError(f"Ошибка SGP4 на контрольном витке {next(sample.error_rows())}")
    for k, (day, fraction) in enumerate(zip(jd, fr)):
        code, r, v = sat.sgp4(day, fraction)
        if code != sample.errors[0, k]:
            raise RuntimeError("Разные коды ошибок одиночного и пакетного SGP4")
        if not code:
            np.testing.assert_allclose(sample.positions[0, k], r, atol=1e-8, rtol=0)
            np.testing.assert_allclose(sample.velocities[0, k], v, atol=1e-11, rtol=0)
    with (out / "one_orbit.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["NORAD_CAT_ID", "t_s", "x_km", "y_km", "z_km",
                         "vx_km_s", "vy_km_s", "vz_km_s", "error"])
        for k, t in enumerate(times):
            writer.writerow([sample.norad[0], t, *sample.positions[0, k],
                             *sample.velocities[0, k], sample.errors[0, k]])

    # Диагностическая сетка, слишком редкая для подсчёта сближений.
    grid = np.r_[np.arange(0, track.duration_s, 3600), track.duration_s]
    valid = np.zeros(len(grid), dtype=int)
    codes, failed = Counter(), set()
    with (out / "errors.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["NORAD_CAT_ID", "UTC", "error"])
        for target, block in synchronized_blocks(catalog, track, grid):
            valid += (block.errors == 0).sum(axis=0)
            for norad, utc, code in block.error_rows():
                codes[int(code)] += 1
                failed.add(int(norad))
                writer.writerow([norad, utc, code])
    with (out / "coverage.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["UTC", "t_s", "target_radius_km", "valid", "failed"])
        for t, r, count in zip(grid, np.linalg.norm(target, axis=1), valid):
            writer.writerow([(track.start_utc + timedelta(seconds=float(t))).isoformat(),
                             t, r, count, len(catalog) - count])
    report = dict(satellites=len(catalog), times=len(grid), valid=int(valid.sum()),
                  failed_satellites=len(failed), errors_by_code=dict(codes),
                  first_norad=int(sample.norad[0]), orbit_samples=len(times))
    text = json.dumps(report, indent=2)
    (out / "summary.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
