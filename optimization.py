"""Отбор интервалов по хорде относительного движения и параллельный расчёт."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, fields
import hashlib
import json
from multiprocessing import get_context
import time

import numpy as np
import pandas as pd
import sgp4
from tqdm import tqdm

import config as cfg
from catalog import load_catalog
from encounters import Counter, Episode, write_results
from integrator import Trajectory
from propagator import initialize_satellite, julian_dates

COARSE_S = 180
WINDOW_S = 21600
ACCEL_LIMIT = 0.03  # км/с², запас для относительного ускорения двух низких орбит
BATCH = 64


def candidates(times, relative, unsafe, threshold):
    """Интервалы, где хорда попадает в расширенную сферу, или прогноз ненадёжен."""
    relative = np.asarray(relative, dtype=float)
    dt = np.diff(times)
    p = relative[:-1]
    delta = np.diff(relative, axis=0)
    length2 = np.sum(delta**2, axis=1)
    u = np.divide(-np.sum(p * delta, axis=1), length2,
                  out=np.zeros_like(length2), where=length2 > 0)
    nearest = p + np.clip(u, 0, 1)[:, None] * delta
    # Для дважды дифференцируемой функции ошибка хорды не больше A Δt² / 8.
    bound = threshold + ACCEL_LIMIT * dt**2 / 8
    take = (np.sum(nearest**2, axis=1) <= bound**2) | unsafe[:-1] | unsafe[1:]
    return times[:-1][take], times[1:][take]


def selected_grid(left, right, begin, end, duration, step):
    """Индексы от общего старта. Пропущенную серию заменяет одна точка снаружи."""
    first = int(np.ceil(begin / step))
    stop = int(np.ceil(end / step))
    # Окна полуоткрытые, последняя точка добавляется отдельно.
    lo = np.maximum(first, np.floor(left / step).astype(int))
    hi = np.minimum(stop, np.ceil(right / step).astype(int) + 1)
    if len(lo):
        starts = np.r_[True, lo[1:] > hi[:-1]]
        ranges = zip(lo[starts], hi[np.r_[starts[1:], True]])
        idx = np.concatenate([np.arange(a, b) for a, b in ranges])
    else:
        idx = np.empty(0, dtype=int)
    outside = np.r_[first, idx + 1]
    outside = outside[(outside < stop) & ~np.isin(outside, idx)]
    all_idx = np.sort(np.r_[idx, outside])
    t = all_idx * step
    calculate = np.isin(all_idx, idx)
    keep = (t >= begin) & (t < end)
    t, calculate = t[keep], calculate[keep]
    if end == duration:
        t = np.append(t, duration)
        calculate = np.append(calculate, True)
    return t, calculate


def positions(sat, dates):
    codes, r, _ = sat.sgp4_array(*dates)
    r[codes != 0] = np.nan
    return r


def scan_one(record, track, duration, steps, coarse, coarse_dates, target):
    sat = initialize_satellite(record)
    xyz = positions(sat, coarse_dates)
    relative = xyz - target
    unsafe = ~np.isfinite(xyz).all(axis=1) | (np.linalg.norm(xyz, axis=1) < 6478)
    results = {}
    for threshold, step in steps.items():
        counter = Counter([sat.satnum], threshold)
        left, right = candidates(coarse, relative, unsafe, threshold)
        evaluations = 0
        # Разбиваем длинные периоды ошибок, чтобы ограничить расход памяти.
        windows = range(0, int(np.ceil(duration)), WINDOW_S) if unsafe.any() else [0]
        for begin in windows:
            end = min(begin + WINDOW_S, duration) if unsafe.any() else duration
            mask = (right > begin) & (left < end)
            t, use = selected_grid(left[mask], right[mask], begin, end, duration, step)
            if not t.size:
                continue
            d = np.full(t.size, threshold + 1.0)
            if use.any():
                fine = t[use]
                r = positions(sat, julian_dates(track.start_utc, fine))
                d[use] = np.linalg.norm(r - track.state_at(fine)[:, :3], axis=1)
                evaluations += len(fine)
            counter.update(t, d[None, :])
        results[str(threshold)] = dict(
            NORAD_CAT_ID=int(sat.satnum), episodes=int(counter.counts[0]),
            samples=int(counter.hits[0]), missing=int(counter.missing[0]),
            evaluated=evaluations, events=[asdict(e) for e in counter.episodes])
    return results


def prepare(track, duration, steps):
    coarse = np.r_[np.arange(0, duration, COARSE_S), duration]
    return (track, duration, steps, coarse, julian_dates(track.start_utc, coarse),
            track.state_at(coarse)[:, :3])


def _init(path, duration, steps):
    global _context
    _context = prepare(Trajectory.load(path), duration, steps)


def _worker(job):
    path, records = job
    rows = [scan_one(row, *_context) for row in records]
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows, allow_nan=False))
    tmp.replace(path)
    return len(rows)


def run(duration=None, workers=4, steps=None):
    started = time.monotonic()
    path = cfg.RESULTS_DIR / "trajectory.npz"
    track = Trajectory.load(path)
    catalog = load_catalog()
    steps = cfg.STEP_S_BY_THRESHOLD_KM if steps is None else steps
    duration = track.duration_s if duration is None else duration
    if not 0 < duration <= track.duration_s or workers < 1:
        raise ValueError("Проверьте длительность и число процессов")
    if not steps or not all(k > 0 and 0 < v <= COARSE_S for k, v in steps.items()):
        raise ValueError("Проверьте пороги и шаги")
    digest = hashlib.sha256(json.dumps([duration, steps, sgp4.__version__]).encode())
    for source in [path, cfg.CATALOG_PATH, *sorted(cfg.ROOT.glob("*.py"))]:
        digest.update(source.read_bytes())
    out = cfg.RESULTS_DIR / "optimized" / digest.hexdigest()[:16]
    cache = out / "checkpoints"
    cache.mkdir(parents=True, exist_ok=True)
    jobs, files = [], []
    for i in range(0, len(catalog), BATCH):
        file = cache / f"{i:05d}.json"
        files.append(file)
        if not file.exists():
            jobs.append((file, catalog.iloc[i:i+BATCH].to_dict("records")))
    print(f"{out} — готово пакетов {len(files)-len(jobs)}/{len(files)}", flush=True)
    if jobs:
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn"), initializer=_init, initargs=(path, duration, steps)) as pool:
            list(tqdm(pool.map(_worker, jobs), total=len(jobs), disable=None))
    rows = [row for file in files for row in json.loads(file.read_text())]
    metrics = dict(duration_s=duration, workers=workers, steps=steps, new_batches=len(jobs),
                   coarse_evaluations=len(rows)*(int(np.ceil(duration/COARSE_S))+1), fine={})
    for threshold, step in steps.items():
        records = [row[str(threshold)] for row in rows]
        events = pd.DataFrame([e for row in records for e in row.pop("events")],
                              columns=[f.name for f in fields(Episode)])
        stats = pd.DataFrame(records)
        np.testing.assert_array_equal(stats.NORAD_CAT_ID, catalog.NORAD_CAT_ID)
        metrics["fine"][threshold] = int(stats.pop("evaluated").sum())
        write_results(out, stats, events, track, duration, threshold, step)
    metrics["elapsed_s"] = time.monotonic() - started
    if jobs or not (out / "metrics.json").exists():
        (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(metrics)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, help="По умолчанию весь подъём")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.seconds, args.workers)
