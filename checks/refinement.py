"""Уточнение эпизодов первых пяти спутников для каждого порога."""
import argparse
from datetime import UTC, timedelta
from math import ceil, isfinite, sqrt

import pandas as pd
from scipy.optimize import brentq, minimize_scalar

import config as cfg
import export
from catalog import load_catalog
from checks.convergence import ranking
from integrator import Trajectory
from optimization import run
from propagator import initialize_satellite, julian_dates


def distance_squared(sat, track, t):
    jd, fraction = julian_dates(track.start_utc, t)
    code, position, _ = sat.sgp4(jd[0], fraction[0])
    if code:
        raise ValueError(f"NORAD {sat.satnum}, t={t}: ошибка SGP4 {code}")
    delta = track.state_at(t)[:3] - position
    value = float(delta @ delta)
    if not isfinite(value):
        raise ValueError(f"NORAD {sat.satnum}, t={t}: нет координат")
    return value


def refine(event, step, duration, d2):
    """Корни на соседних шагах и минимум в окрестности лучшего отсчёта."""
    if event.uncertain:
        raise ValueError("Эпизод с пропуском прогноза")
    limit = event.threshold_km ** 2

    def residual(t):
        return d2(t) - limit

    # Последний интервал может быть короче шага.
    before = max(0., event.first_s - step)
    if event.first_s == duration:
        before = max(0., (ceil(duration / step) - 1) * step)
    after = min(duration, event.last_s + step)
    entry = 0. if event.open_start else brentq(residual, before, event.first_s, xtol=1e-9)
    exit_s = duration if event.open_end else brentq(residual, event.last_s, after, xtol=1e-9)
    center = event.closest_s
    lo = max(entry, center - step)
    hi = min(exit_s, center + step)
    # Отсчитываем время от центра, чтобы точность не зависела от даты пролёта.
    candidates = [entry, exit_s, center, lo, hi]
    if hi > lo:
        result = minimize_scalar(lambda dt: d2(center + dt), bounds=(lo-center, hi-center),
                                 method="bounded", options={"xatol": 1e-8})
        if not result.success:
            raise RuntimeError(result.message)
        candidates.append(center + result.x)
    closest = min(candidates, key=d2)
    return dict(entry_s=entry, closest_s=closest, exit_s=exit_s,
                duration_s=exit_s-entry, min_km=sqrt(d2(closest)),
                open_start=event.open_start, open_end=event.open_end)


def process(folder, out, track, catalog, threshold, step):
    stats = pd.read_csv(folder / f"counts_{threshold}km.csv")
    events = pd.read_csv(folder / f"episodes_{threshold}km.csv")
    rows = []
    for rank, leader in enumerate(ranking(stats).itertuples(), 1):
        norad = leader.NORAD_CAT_ID
        sat = initialize_satellite(catalog.loc[norad].to_dict())
        group = events[events.norad == norad].sort_values("first_s")
        if len(group) != leader.episodes:
            raise ValueError(f"Не совпадает число эпизодов NORAD {norad}")
        for number, event in enumerate(group.itertuples(), 1):
            values = refine(event, step, track.duration_s,
                            lambda t: distance_squared(sat, track, t))
            for key in ("entry", "closest", "exit"):
                instant = track.start_utc + timedelta(seconds=values[key + "_s"])
                values[key + "_utc"] = instant.astimezone(UTC).isoformat(timespec="microseconds")
            rows.append(dict(norad=norad, threshold_km=threshold, rank=rank, episode=number,
                             step_s=step, grid_closest_s=event.closest_s,
                             grid_min_km=event.min_km, **values))
    table = pd.DataFrame(rows)
    export.write_table(out / f"refined_{threshold}km.csv", table)
    print(threshold, len(table), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    steps = {k: v / 2 for k, v in cfg.STEP_S_BY_THRESHOLD_KM.items()}
    folder = run(workers=parser.parse_args().workers, steps=steps)
    track = Trajectory.load(cfg.RESULTS_DIR / "trajectory.npz")
    catalog = load_catalog().set_index("NORAD_CAT_ID", drop=False)
    out = cfg.RESULTS_DIR / "refined" / folder.name
    out.mkdir(parents=True, exist_ok=True)
    for threshold, step in steps.items():
        process(folder, out, track, catalog, threshold, step)
    print(out)


if __name__ == "__main__":
    main()
