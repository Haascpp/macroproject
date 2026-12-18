"""Итоговый отчёт по сохранённым результатам двух сеток."""
import argparse
import json
from datetime import timedelta
from functools import partial

import config as cfg
import export

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import RESULTS_DIR as root
from integrator import Trajectory, final_mean_axis_km
from orbital import orbital_parameters
from catalog import load_catalog
from optimization import ACCEL_LIMIT, COARSE_S

ink, teal = "#162F49", "#00766F"
plt.rcParams["pdf.fonttype"] = 42


def page(n, title):
    fig = plt.figure(figsize=(8.27, 11.69))
    def put(y, s, size=11, bold=False, x=.08, color=ink):
        fig.text(x, y, s, fontsize=size, va="top", color=color, linespacing=1.48,
                 weight="bold" if bold else "normal")
    put(.948, "STARLINK     /     ОРБИТАЛЬНАЯ ДИНАМИКА", 10, True, color=teal)
    put(.901, title, 21, True)
    put(.055, "Модельный прогноз   •   UTC", 9, color=teal)
    put(.055, f"{n:02}   /   04", 9, True, .85)
    return fig, put


def table(fig, y, rows, widths, height=.036):
    for i, row in enumerate(rows):
        top = y - i*height
        color = ink if i == 0 else ("#E7F3F2" if i%2 else "#F3F6F9")
        fig.add_artist(plt.Rectangle((.08, top-height), .84, height, fc=color, ec="none"))
        for j, value in enumerate(row):
            fig.text(.095+sum(widths[:j]), top-height/2, str(value), va="center",
                     fontsize=10, color="white" if i==0 else ink, weight="bold" if not i or not j else "normal")


def num(n):
    return f"{n:,}".replace(",", " ")


def collect(pair, track):
    base, fine = pair.split("_")
    tables = []
    expected_ids = set(load_catalog().NORAD_CAT_ID)
    end = track.start_utc + timedelta(seconds=track.duration_s)
    summary = pd.read_csv(root/"convergence"/f"{base}_{fine}"/"summary.csv")
    if not 1 <= len(summary) <= 3 or not summary.threshold_km.is_unique:
        raise ValueError("Макет отчёта рассчитан на один–три разных порога")
    missing = {}
    leaders = []
    for r in summary.itertuples():
        k = r.threshold_km
        stats = pd.read_csv(root/"optimized"/fine/f"counts_{k}km.csv")
        stats = stats.sort_values(["episodes","NORAD_CAT_ID"], ascending=[False,True])
        events = pd.read_csv(root/"refined"/fine/f"refined_{k}km.csv")
        if not (stats.start_utc.eq(track.start_utc.isoformat()).all()
                and stats.end_utc.eq(end.isoformat()).all()):
            raise ValueError("Время расчёта не совпадает с траекторией")
        if not stats.NORAD_CAT_ID.is_unique or set(stats.NORAD_CAT_ID) != expected_ids:
            raise ValueError(f"Состав каталога изменился для порога {k} км")
        if (stats.episodes.sum() != r.fine_episodes or stats.samples.sum() != r.fine_samples
                or not stats.step_s.eq(r.fine_step_s).all()):
            raise ValueError(f"Сводка и статистика расходятся для порога {k} км")
        top = stats.head().set_index("NORAD_CAT_ID").episodes
        if events.groupby("norad").size().to_dict() != top[top > 0].to_dict():
            raise ValueError(f"Неполные данные лидеров для порога {k} км")
        if not events.closest_s.between(events.entry_s, events.exit_s).all():
            raise ValueError("Момент минимума вне эпизода")
        missing[k] = stats.set_index("NORAD_CAT_ID").missing
        tables.append((k, r.fine_step_s, stats, events))
        for s in stats.head().itertuples():
            group = events[events.norad == s.NORAD_CAT_ID]
            if group.empty:
                leaders.append([k, s.NORAD_CAT_ID, 0, num(s.samples), "—", "—"])
                continue
            e = group.loc[group.min_km.idxmin()]
            leaders.append([k,s.NORAD_CAT_ID,s.episodes,num(s.samples),
                            f"{e.min_km:.3f}".replace(".",","), pd.Timestamp(e.closest_utc).strftime("%d.%m %H:%M:%S.%f")[:-3]])
    gaps = pd.DataFrame(missing).sort_index()
    gaps = gaps[gaps.max(axis=1)>0]
    return summary, leaders, gaps, tables


def report(pdf, *, summary, leaders, gaps, tables, track):
    end = track.start_utc + timedelta(seconds=track.duration_s)
    validation = json.loads((root / "figures" / "validation.json").read_text())
    first = orbital_parameters(track.states[0])
    closest = summary.loc[summary.threshold_km.idxmin()]
    orbit = orbital_parameters(track.states[-1])
    mean_axis = final_mean_axis_km(track)
    if abs(mean_axis - cfg.EARTH_RADIUS_KM - cfg.TARGET_ALTITUDE_KM) >= .001:
        raise ValueError("Траектория не соответствует целевой высоте")
    fig, t = page(1,"Сближения при подъёме орбиты")
    t(.835,f"За {track.duration_s/86400:.2f} суток подъёма зарегистрировано {num(int(closest.fine_episodes))} эпизодов\nна расстоянии до {closest.threshold_km:g} км от спутников Starlink.",12,True)
    t(.751,f"Начало   {track.start_utc:%d.%m.%Y %H:%M:%S} UTC          Конец   {end:%d.%m.%Y %H:%M:%S.%f} UTC",10)
    table(fig,.705,[["Порог","Шаг, с","Сближения","Отсчёты внутри","Сумма, ч"]]+
          [[f"≤ {r.threshold_km} км",str(r.fine_step_s).replace(".",","),num(r.fine_episodes),
            num(r.fine_samples),f"{r.fine_exposure_s/3600:.2f}".replace(".",",")] for r in summary.itertuples()],
          [.15,.13,.18,.22,.16])
    t(.537,"Сумма равна числу отсчётов, умноженному на шаг. Одновременные пролёты\nразных спутников учитываются отдельно. Пороги вложены, складывать строки нельзя.",9.6)
    ax = fig.add_axes([.16,.258,.735,.202])
    ax.plot(track.times/86400,np.linalg.norm(track.states[:,:3],axis=1)-cfg.EARTH_RADIUS_KM,lw=.38,color=teal)
    ax.axhline(cfg.TARGET_ALTITUDE_KM,ls="--",color=ink,lw=.9)
    ax.set(xlabel="Время от старта, сутки",ylabel="Высота, км",xlim=(0,track.duration_s/86400))
    ax.grid(alpha=.22)
    ax.spines[["top","right"]].set_visible(False)
    t(.175,"Почему график образует полосу",13,True)
    t(.14,f"Высота меняется в течение каждого витка. В конце подъёма средняя за виток\nбольшая полуось составила {mean_axis:.3f} км. В момент отключения тяги\nаппарат находился на высоте {orbit.altitude_km:.2f} км.",10.5)
    pdf.savefig(fig)
    plt.close(fig)

    fig,t = page(2,"Траектория и проверка модели")
    t(.831,"Начальные условия",14,True,color=teal)
    t(.79,f"Масса аппарата {cfg.MASS_KG:g} кг, тяга {cfg.THRUST_N*1000:g} мН направлена по скорости.\nНачальная высота {first.altitude_km:g} км при радиусе Земли {cfg.EARTH_RADIUS_KM:g} км.\nНаклонение {first.inclination_deg:g}°, долгота восходящего узла {cfg.RAAN_DEG:g}°, аргумент широты {cfg.ARGUMENT_OF_LATITUDE_DEG:g}°.",10.5)
    t(.678,f"r₀ = {np.array2string(track.states[0,:3], precision=4)} км     •     v₀ = {np.array2string(track.states[0,3:], precision=6)} км/с",9,True)
    t(.62,"Уравнение движения",14,True,color=teal)
    t(.57,r"$\ddot{\mathbf{r}}=-\frac{\mu}{r^3}\mathbf{r}+\frac{\delta}{r^5}\,(x(q-1),\ y(q-1),\ z(q-3))+\frac{F}{m}\frac{\mathbf{v}}{|\mathbf{v}|},\quad q=5z^2/r^2$",14)
    t(.499,f"Здесь μ = {cfg.MU_KM3_S2} км³/с², δ = {cfg.DELTA_KM5_S2} км⁵/с² уже включает J₂.\nУскорение тяги {cfg.THRUST_ACCEL_KM_S2:g} км/с². Интегратор DOP853 выбирает шаг\nадаптивно. Между сохранёнными узлами с шагом {track.times[1]:g} с положение аппарата\nвосстанавливается кубическим сплайном.",10.5)
    t(.38,"Орбита в момент отключения тяги",14,True,color=teal)
    table(fig,.33,[["Высота перигея","Высота апогея","Эксцентриситет","Наклонение"],
                  [f"{orbit.perigee_altitude_km:.3f} км",f"{orbit.apogee_altitude_km:.3f} км",f"{orbit.eccentricity:.8f}",f"{orbit.inclination_deg:.3f}°"]],[.21,.2,.23,.2])
    t(.23,f"Целевая высота {cfg.TARGET_ALTITUDE_KM:g} км задаётся по средней большой полуоси.\nОтдельный манёвр скругления не моделировался.\n\nПри ужесточении допусков время подъёма изменилось на {validation['duration_difference_s']:.4g} с,\nмаксимальное расхождение положений составило {validation['max_position_difference_m']:.4g} м. Относительная\nневязка между работой тяги и приростом энергии составила {validation['work_relative_residual']:.3g}.",10.4)
    pdf.savefig(fig)
    plt.close(fig)

    fig,t = page(3,"Как выбран шаг поиска")
    t(.83,"Каждая непрерывная серия отсчётов с d ≤ D для одного спутника образует\nодин эпизод. Пропущенный прогноз сам по себе не завершает эпизод.\nДля каждого порога сопоставляем эпизоды на двух сетках по пересечению\nинтервалов одного спутника. В итоговые таблицы попадают результаты\nрасчёта с меньшим шагом.",10.6)
    table(fig,.676,[["Порог","Шаг, с","Эпизоды","Новых","Макс. сдвиг¹"]]+
        [[f"{r.threshold_km} км",f"{r.base_step_s} → {r.fine_step_s}".replace(".",","),
          f"{num(r.base_episodes)} → {num(r.fine_episodes)}",r.new,
          f"{r.max_shift_s:g} с".replace(".",",")] for r in summary.itertuples()],
        [.115,.196,.22,.115,.194])
    t(.516,"¹ Сдвиг времени ближайшего подхода между сетками для совпавших эпизодов.",9)
    t(.469,f"Потерянных эпизодов по всем порогам: {summary.lost.sum()}. Совпадение порядка лидеров\nнаблюдается для {summary.same_order.sum()} из {len(summary)} порогов. Короткие касательные пролёты могут\nостаться между отсчётами обеих сеток.",10.6)
    t(.373,"Отбор интервалов",13,True,color=teal)
    t(.332,f"Через каждые {COARSE_S:g} с вычисляется относительное положение. Интервал\nпропускается, если расстояние до хорды превышает порог с запасом\nAΔt²/8 = {ACCEL_LIMIT*COARSE_S**2/8:g} км. Принята оценка относительного ускорения A = {ACCEL_LIMIT:g} км/с².\nПри ошибке SGP4 на границе выполняется проверка на мелкой сетке.",10.5)
    t(.21,"Ограничения прогноза",13,True,color=teal)
    t(.17,f"Использован один снимок CelesTrak для {num(len(tables[0][2]))} спутников и SGP4 (WGS72).\nРазличием TEME и инерциальной системы пренебрегли по условию.\nСпутников с пропусками: {len(gaps)}. Счётчики относятся только к доступным данным.\nРасчёт не даёт вероятности столкновения.",10.4)
    pdf.savefig(fig)
    plt.close(fig)

    fig,t = page(4,"Пять лидеров для каждого порога")
    t(.838,"Рейтинг определяется числом эпизодов, при равенстве первым идёт меньший\nномер NORAD. Для каждого спутника показан ближайший из его пролётов.\nВремя указано в UTC.",10.5)
    table(fig,.749,[["Км","NORAD","Эпизоды","Отсчёты","Мин., км","Момент минимума, UTC"]]+leaders,
          [.067,.105,.11,.11,.114,.334],.028)
    t(.275,"Как уточнялись моменты",13,True,color=teal)
    t(.235,f"Для входа и выхода метод Брента находит корни d²(t) − D² = 0. Между\nсоседями лучшего отсчёта минимизируется d²(t) с повторным расчётом\nобеих позиций. В файлах times_* приведены записи лидеров ({sum(len(t[3]) for t in tables)}).",10.4)
    t(.14,"Данные и методика",10,True)
    t(.116,"celestrak.org/NORAD/elements/     •     celestrak.org/publications/AIAA/2006-6753/",9)
    pdf.savefig(fig)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", help="Имя подпапки results/convergence")
    pair = parser.parse_args().pair
    pairs = [p.parent.name for p in (root / "convergence").glob("*/summary.csv")]
    if pair is None and len(pairs) == 1:
        pair = pairs[0]
    if pair not in pairs:
        parser.error("Укажите --pair из доступных расчётов: " + ", ".join(sorted(pairs)))
    track = Trajectory.load(root / "trajectory.npz")
    summary, leaders, gaps, tables = collect(pair, track)
    render = partial(report, summary=summary, leaders=leaders, gaps=gaps,
                     tables=tables, track=track)
    export.write_final(root / "final", tables, gaps, render, [
        root / "sgp4" / "errors.csv", root / "figures" / "validation.json",
        root / "convergence" / pair / "summary.csv",
    ])


if __name__ == "__main__":
    main()
