"""Запись результатов моделирования и сборка итогового комплекта."""
import csv
import json
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd


def write_json(path, data, *, indent=2, newline=True):
    text = json.dumps(data, indent=indent, allow_nan=False)
    path.write_text(text + ("\n" if newline else ""), encoding="utf-8")
    return text


def write_checkpoint(path, rows):
    tmp = path.with_suffix(".tmp")
    write_json(tmp, rows, indent=None, newline=False)
    tmp.replace(path)


def write_trajectory(path, track):
    np.savez_compressed(path, times=track.times, states=track.states,
                        start_utc=track.start_utc.isoformat())


def write_table(path, table, **options):
    table.to_csv(path, index=False, **options)


@contextmanager
def csv_rows(path, header):
    """Потоковая запись диагностики SGP4 без накопления строк в памяти."""
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        yield writer


def write_plot(path, figure):
    figure.savefig(path, dpi=150)


def write_scene(path, scene):
    scene.write_html(path, include_plotlyjs=True)


def write_results(out, stats, events, track, duration, threshold, step):
    stats = stats.copy()
    events = events.copy()
    stats["step_s"] = step
    stats["start_utc"] = track.start_utc.isoformat()
    stats["end_utc"] = (track.start_utc + timedelta(seconds=duration)).isoformat()
    for key in ("first", "last", "closest"):
        events[key + "_utc"] = track.start_utc + pd.to_timedelta(events[key + "_s"], unit="s")
    write_table(out / f"counts_{threshold}km.csv", stats)
    write_table(out / f"episodes_{threshold}km.csv", events)
    print(f"{threshold} км — {len(events)} эпизодов, {stats.samples.sum()} попаданий, "
          f"{stats.missing.sum()} пропусков", flush=True)



def write_final_tables(out, tables, gaps):
    """Таблицы для сдачи с русскими заголовками и UTF-8 BOM."""
    paths = []
    for threshold, step, stats, events in tables:
        counts = out / f"counts_{threshold}km.csv"
        times = out / f"times_{threshold}km.csv"
        write_table(
            counts, stats[["NORAD_CAT_ID", "episodes", "samples"]],
            header=["NORAD", "Число сближений",
                    f"Отсчёты до {threshold} км включительно (шаг {step} с)"],
            encoding="utf-8-sig",
        )
        write_table(
            times, events[["norad", "episode", "entry_utc", "closest_utc",
                           "exit_utc", "min_km", "duration_s"]],
            header=["NORAD", "Эпизод", "Вход UTC", "Минимум UTC", "Выход UTC",
                    "Минимум (км)", "Длительность (с)"],
            encoding="utf-8-sig", float_format="%.6f",
        )
        paths.extend([counts, times])
    missing = out / "missing.csv"
    write_table(missing, gaps.reset_index())
    return [*paths, missing]


def write_final(out, tables, gaps, render, attachments):
    """Собрать комплект во временной папке, исключая файлы старых запусков."""
    from matplotlib.backends.backend_pdf import PdfPages

    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as folder:
        stage = Path(folder)
        pdf_path = stage / "starlink.pdf"
        with PdfPages(pdf_path) as pdf:
            render(pdf)
        files = [pdf_path, *write_final_tables(stage, tables, gaps)]
        archive = stage / "starlink-final.zip"
        with ZipFile(archive, "w", ZIP_DEFLATED) as z:
            for path in [*files, *attachments]:
                z.write(path, path.name)
            z.writestr("README.txt", ARCHIVE_README)
        for path in [*files, archive]:
            path.replace(out / path.name)


ARCHIVE_README = (
    "counts — все спутники по убыванию числа эпизодов. times — пятёрки.\n"
    "Число в имени файла — порог в км. Время UTC. Разделитель CSV — запятая.\n"
    "missing — число пропущенных отсчётов по порогам в км. errors — ошибки SGP4 "
    "на отдельной часовой контрольной сетке. summary — сравнение шагов.\n"
    "validation — проверка траектории. Данные и ограничения описаны в отчёте."
)
