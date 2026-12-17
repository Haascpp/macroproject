"""Чтение и статистика локального каталога CelesTrak OMM CSV."""
import json

import numpy as np
import pandas as pd

import config as cfg

TEXT = ("OBJECT_NAME", "OBJECT_ID", "CLASSIFICATION_TYPE")
INTEGERS = ("NORAD_CAT_ID", "EPHEMERIS_TYPE", "ELEMENT_SET_NO", "REV_AT_EPOCH")
ANGLES = ("RA_OF_ASC_NODE", "ARG_OF_PERICENTER", "MEAN_ANOMALY")
NUMERIC = (*INTEGERS, *ANGLES, "MEAN_MOTION", "ECCENTRICITY", "INCLINATION",
           "BSTAR", "MEAN_MOTION_DOT", "MEAN_MOTION_DDOT")
REQUIRED = (*TEXT, *NUMERIC, "EPOCH")


def _reject(mask, column, reason):
    if mask.any():
        rows = (np.flatnonzero(mask)[:5] + 2).tolist()
        raise ValueError(f"{column} — {reason}. Строки CSV (до пяти): {rows}")


def load_catalog(path=cfg.CATALOG_PATH):
    """Проверить все записи, сохранив единицы OMM. Эпохи переводятся в UTC."""
    df = pd.read_csv(path, dtype=str, encoding="utf-8-sig", skip_blank_lines=False)
    missing = sorted(set(REQUIRED) - set(df))
    if missing:
        raise ValueError("Отсутствуют столбцы " + ", ".join(missing))
    if df.empty:
        raise ValueError("Пустой каталог")
    for col in REQUIRED:
        df[col] = df[col].str.strip()
        _reject(df[col].isna() | df[col].eq(""), col, "пропуск")
    df["EPOCH"] = pd.to_datetime(df.EPOCH, format="ISO8601", utc=True, errors="coerce")
    _reject(df.EPOCH.isna(), "EPOCH", "неверная дата")
    for col in NUMERIC:
        values = pd.to_numeric(df[col], errors="coerce")
        _reject(~np.isfinite(values), col, "ожидалось конечное число")
        if col in INTEGERS:
            _reject((values % 1 != 0) | (values < 0) | (values >= 2**63),
                    col, "ожидалось неотрицательное целое")
            values = values.astype("int64")
        df[col] = values
    _reject(df.NORAD_CAT_ID <= 0, "NORAD_CAT_ID", "номер должен быть положительным")
    _reject(df.NORAD_CAT_ID.duplicated(keep=False), "NORAD_CAT_ID", "повтор номера")
    _reject(df.MEAN_MOTION <= 0, "MEAN_MOTION", "ожидалось n > 0")
    _reject(~df.ECCENTRICITY.between(0, 1, inclusive="left"), "ECCENTRICITY", "нужно 0 ≤ e < 1")
    _reject(~df.INCLINATION.between(0, 180), "INCLINATION", "вне диапазона 0–180°")
    for col in ANGLES:
        _reject(~df[col].between(0, 360, inclusive="left"), col, "нужно 0 ≤ угол < 360°")
    return df


def estimated_height_km(mean_motion):
    """Кеплеровская оценка a − R по среднему движению в оборотах за сутки."""
    n = np.asarray(mean_motion) * (2 * np.pi / 86400)
    return np.cbrt(cfg.MU_KM3_S2 / n**2) - cfg.EARTH_RADIUS_KM


def summary(df):
    height = estimated_height_km(df.MEAN_MOTION)
    low, high = cfg.INITIAL_ALTITUDE_KM, cfg.TARGET_ALTITUDE_KM
    result = dict(count=len(df), unique_norad=int(df.NORAD_CAT_ID.nunique()),
                  epoch_min_utc=df.EPOCH.min().isoformat(),
                  epoch_median_utc=df.EPOCH.median().isoformat(),
                  epoch_max_utc=df.EPOCH.max().isoformat(),
                  band_km=[low, high], below=int((height < low).sum()),
                  within=int(((height >= low) & (height <= high)).sum()),
                  above=int((height > high).sum()))
    for name, values in [("estimated_height_km", height), ("inclination_deg", df.INCLINATION),
                         ("eccentricity", df.ECCENTRICITY), ("mean_motion_rev_day", df.MEAN_MOTION)]:
        result[name] = dict(min=float(np.min(values)), median=float(np.median(values)),
                            mean=float(np.mean(values)), max=float(np.max(values)))
    return result


def distribution_plot(df):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(12, 8), layout="constrained")
    top, bottom = fig.subplots(2, 1)
    ink, teal, orange = "#142e47", "#007779", "#b7471c"
    fig.suptitle(f"Starlink  ·  {len(df):,} спутников".replace(",", " "),
                 fontsize=20, color=ink, weight="bold")
    low, high = cfg.INITIAL_ALTITUDE_KM, cfg.TARGET_ALTITUDE_KM
    top.axvspan(low, high, color="#e1f3ec", label=f"Подъём аппарата  ·  {low:g}–{high:g} км")
    top.legend(frameon=False, loc="upper left")
    for ax, values, step, title, color in [
        (top, estimated_height_km(df.MEAN_MOTION), 5, "Оценка высоты a − R, км", teal),
        (bottom, df.INCLINATION, 1, "Наклонение орбиты, °", orange),
    ]:
        edges = np.arange(np.floor(min(values)/step)-.5, np.ceil(max(values)/step)+1.5) * step
        counts, bins, bars = ax.hist(values, bins=edges, color=color, rwidth=.9)
        ax.bar_label(bars, labels=[str(int(n)) if n >= .12*max(counts) else "" for n in counts],
                     fontsize=9, padding=3, color=ink)
        ax.set_ylim(0, max(counts)*1.17)
        ax.set_title(title, loc="left", color=ink, weight="bold")
        ax.set_title(f"Ширина интервала — {step} " + ("км" if ax is top else "°"), loc="right", fontsize=10)
        ax.set_ylabel("Число спутников")
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dce6ec")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors=ink)
    return fig


def main():
    df = load_catalog()
    out = cfg.RESULTS_DIR / "catalog"
    out.mkdir(parents=True, exist_ok=True)
    stats = summary(df)
    report = json.dumps(stats, indent=2, allow_nan=False)
    (out / "summary.json").write_text(report + "\n", encoding="utf-8")
    df.assign(ESTIMATED_HEIGHT_KM=estimated_height_km(df.MEAN_MOTION)).to_csv(
        out / "satellites.csv", index=False, date_format="%Y-%m-%dT%H:%M:%S.%fZ")
    distribution_plot(df).savefig(out / "distributions.png", dpi=150)
    print(report)


if __name__ == "__main__":
    main()
