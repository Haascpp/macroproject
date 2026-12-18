"""Сравнение сближений на вложенных сетках за весь подъём."""
import argparse

import pandas as pd

import config as cfg
import export
from optimization import run


def ranking(stats):
    return stats.sort_values(["episodes", "NORAD_CAT_ID"], ascending=[False, True]).head(5)


def compare_events(base, fine):
    """Пересечение интервалов попаданий одного NORAD, включая общую точку."""
    def ordered(frame):
        return list(frame.sort_values(["norad", "first_s"]).itertuples(index=False))

    a, b = ordered(base), ordered(fine)
    i = j = 0
    pairs = []
    left, right = [0] * len(a), [0] * len(b)
    while i < len(a) and j < len(b):
        x, y = a[i], b[j]
        if x.norad < y.norad or (x.norad == y.norad and x.last_s < y.first_s):
            i += 1
        elif y.norad < x.norad or y.last_s < x.first_s:
            j += 1
        else:
            pairs.append((i, j))
            left[i] += 1
            right[j] += 1
            if x.last_s <= y.last_s:
                i += 1
            if y.last_s <= x.last_s:
                j += 1

    rows = []
    def add(status, x=None, y=None):
        row = dict(norad=(x or y).norad, status=status)
        for label, event in (("base", x), ("fine", y)):
            if event:
                for key in ("first_s", "last_s", "closest_s", "min_km", "uncertain"):
                    row[f"{label}_{key}"] = getattr(event, key)
        if status == "matched":
            row["shift_s"] = abs(x.closest_s - y.closest_s)
            row["improvement_km"] = x.min_km - y.min_km
        rows.append(row)

    for i, j in pairs:
        add("matched" if left[i] == right[j] == 1 else "multiple", a[i], b[j])
    for event, count in zip(a, left):
        if not count:
            add("lost", x=event)
    for event, count in zip(b, right):
        if not count:
            add("new", y=event)
    return pd.DataFrame(rows, columns=["norad", "status", *(
        f"{label}_{key}" for label in ("base", "fine")
        for key in ("first_s", "last_s", "closest_s", "min_km", "uncertain")
    ), "shift_s", "improvement_km"])


def report(base, fine, out, threshold):
    stats = [pd.read_csv(folder / f"counts_{threshold}km.csv") for folder in (base, fine)]
    events = [pd.read_csv(folder / f"episodes_{threshold}km.csv") for folder in (base, fine)]
    detail = compare_events(*events)
    export.write_table(out / f"comparison_{threshold}km.csv", detail)
    summary = dict(threshold_km=threshold)
    tops = []
    for label, table, frame in zip(("base", "fine"), stats, events):
        step = table.step_s.iloc[0]
        top = ranking(table)
        tops.append(top.NORAD_CAT_ID.tolist())
        summary.update({f"{label}_step_s": step, f"{label}_episodes": len(frame),
                        f"{label}_samples": table.samples.sum(),
                        f"{label}_exposure_s": table.samples.sum() * step,
                        f"{label}_missing_ids": (table.missing > 0).sum(),
                        f"{label}_uncertain": frame.uncertain.sum(),
                        f"{label}_top5": " ".join(map(str, tops[-1])),
                        f"{label}_top_counts": " ".join(map(str, top.episodes))})
    for status in ("matched", "new", "lost", "multiple"):
        summary[status] = (detail.status == status).sum()
    summary.update(same_top5=set(tops[0]) == set(tops[1]), same_order=tops[0] == tops[1],
                   mean_shift_s=detail.shift_s.mean(), max_shift_s=detail.shift_s.max(),
                   max_improvement_km=detail.improvement_km.max())
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    workers = parser.parse_args().workers
    steps = cfg.STEP_S_BY_THRESHOLD_KM
    base = run(workers=workers)
    fine = run(workers=workers, steps={k: v / 2 for k, v in steps.items()})
    out = cfg.RESULTS_DIR / "convergence" / f"{base.name}_{fine.name}"
    out.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame([report(base, fine, out, k) for k in steps])
    export.write_table(out / "summary.csv", summary)
    print(out)
    print(summary.T.to_string())


if __name__ == "__main__":
    main()
