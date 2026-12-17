"""Прямой подсчёт сближений на фиксированной сетке, без отсева спутников."""
import argparse
from dataclasses import asdict, dataclass, fields
from datetime import timedelta
from math import ceil

import numpy as np
import pandas as pd

import config as cfg
from catalog import load_catalog
from integrator import Trajectory
from propagator import Propagator


@dataclass
class Episode:
    norad: int
    threshold_km: float
    first_s: float
    last_s: float
    closest_s: float
    min_km: float
    samples: int = 0
    open_start: bool = False
    open_end: bool = False
    uncertain: bool = False


class Counter:
    """Сохраняет состояние до следующего валидного отсчёта каждого спутника."""

    def __init__(self, norad, threshold):
        self.ids = np.asarray(norad)
        self.threshold = threshold
        self.current = [None] * len(self.ids)
        self.episodes = []
        self.missing = np.zeros(len(self.ids), dtype=np.int64)
        self.gap = np.zeros(len(self.ids), dtype=bool)
        self.hits = np.zeros(len(self.ids), dtype=np.int64)
        self.counts = np.zeros(len(self.ids), dtype=np.int64)
        self.last = None

    def update(self, times, distances):
        t = np.asarray(times, dtype=float)
        d = np.asarray(distances, dtype=float)
        if (t.ndim != 1 or not t.size or not np.isfinite(t).all()
                or np.any(np.diff(t) <= 0) or (self.last is not None and t[0] <= self.last)):
            raise ValueError("Время должно строго возрастать без повторов")
        if d.shape != (len(self.ids), len(t)) or np.any(d < 0):
            raise ValueError("Ожидаются неотрицательные расстояния по спутникам и времени")
        valid = np.isfinite(d)
        inside = valid & (d <= self.threshold)
        self.hits += inside.sum(axis=1)
        self.missing += (~valid).sum(axis=1)
        for i, norad in enumerate(self.ids):
            event = self.current[i]
            if valid[i].all() and not inside[i].any() and event is None:
                self.gap[i] = False
                continue
            # По границам серий обрабатываем сразу целые участки одного типа.
            status = np.where(valid[i], inside[i].astype(np.int8), -1)
            edges = np.r_[0, np.flatnonzero(np.diff(status)) + 1, len(t)]
            for left, right in zip(edges[:-1], edges[1:]):
                if status[left] == -1:
                    self.gap[i] = True
                    if event is not None:
                        event.uncertain = True
                    continue
                if status[left] == 0:
                    if event is not None:
                        event.open_end = False
                        event = None
                else:
                    k = left + np.argmin(d[i, left:right])
                    if event is None:
                        event = Episode(int(norad), self.threshold, t[left], t[left],
                                        t[k], d[i, k], open_start=bool(self.last is None and left == 0),
                                        open_end=True, uncertain=bool(self.gap[i]))
                        self.episodes.append(event)
                        self.counts[i] += 1
                    event.samples += int(right - left)
                    event.last_s = t[right - 1]
                    if d[i, k] < event.min_km:
                        event.closest_s, event.min_km = t[k], d[i, k]
                self.gap[i] = False
            self.current[i] = event
        self.last = t[-1]

    def table(self):
        return pd.DataFrame(dict(NORAD_CAT_ID=self.ids, episodes=self.counts,
                                 samples=self.hits, missing=self.missing))


def time_blocks(duration, step, size):
    """Начало и конец включаются по одному разу, даже при неполном шаге."""
    if not (duration > 0 and step > 0 and size > 0):
        raise ValueError("Длительность, шаг и размер блока должны быть положительными")
    n = ceil(duration / step)
    for start in range(0, n, size):
        t = np.arange(start, min(start + size, n)) * step
        t = t[t < duration]
        if start + size >= n:
            t = np.append(t, duration)
        if len(t):
            yield t


def scan(catalog, track, duration, threshold, step, batch_size=128, block_size=2048):
    """Вернуть статистику и эпизоды на сетке от старта до duration включительно."""
    if not 0 < duration <= track.duration_s or threshold <= 0 or batch_size <= 0:
        raise ValueError("Проверьте интервал, порог и размер пакета")
    tables, events = [], []
    for i in range(0, len(catalog), batch_size):
        batch = Propagator(catalog.iloc[i:i + batch_size])
        counter = Counter(batch.norad, threshold)
        for t in time_blocks(duration, step, block_size):
            prediction = batch.predict(track.start_utc, t)
            delta = prediction.positions - track.state_at(t)[None, :, :3]
            counter.update(t, np.linalg.norm(delta, axis=2))
        tables.append(counter.table())
        events.extend(asdict(e) for e in counter.episodes)
    return pd.concat(tables, ignore_index=True), pd.DataFrame(
        events, columns=[f.name for f in fields(Episode)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--seconds", type=float, default=600, help="Длина расчёта от старта")
    mode.add_argument("--full", action="store_true", help="Весь подъём прямым перебором")
    args = parser.parse_args()
    track = Trajectory.load(cfg.RESULTS_DIR / "trajectory.npz")
    catalog = load_catalog()
    duration = track.duration_s if args.full else args.seconds
    if not 0 < duration <= track.duration_s:
        parser.error("Длительность вне интервала траектории")
    out = cfg.RESULTS_DIR / "encounters" / ("full" if args.full else f"{duration:g}s")
    out.mkdir(parents=True, exist_ok=True)
    for threshold, step in cfg.STEP_S_BY_THRESHOLD_KM.items():
        stats, events = scan(catalog, track, duration, threshold, step)
        write_results(out, stats, events, track, duration, threshold, step)


def write_results(out, stats, events, track, duration, threshold, step):
    stats["step_s"] = step
    stats["start_utc"] = track.start_utc.isoformat()
    stats["end_utc"] = (track.start_utc + timedelta(seconds=duration)).isoformat()
    for key in ("first", "last", "closest"):
        events[key + "_utc"] = track.start_utc + pd.to_timedelta(events[key + "_s"], unit="s")
    stats.to_csv(out / f"counts_{threshold}km.csv", index=False)
    events.to_csv(out / f"episodes_{threshold}km.csv", index=False)
    print(f"{threshold} км — {len(events)} эпизодов, {stats.samples.sum()} попаданий, "
          f"{stats.missing.sum()} пропусков", flush=True)


if __name__ == "__main__":
    main()
