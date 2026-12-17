"""Итоговый отчёт для зафиксированной пары расчётов 17 декабря 2026 г."""
from zipfile import ZipFile, ZIP_DEFLATED

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd

from config import RESULTS_DIR as root
from integrator import Trajectory, final_mean_axis_km
from orbital import orbital_parameters

base, fine = "5508593b0e9f7d23", "26d7d292980f8ad6"
out = root / "final"
ink, teal = "#162F49", "#00766F"
plt.rcParams["pdf.fonttype"] = 42


def page(n, title):
    fig = plt.figure(figsize=(8.27, 11.69))
    def put(y, s, size=11, bold=False, x=.08, color=ink):
        fig.text(x, y, s, fontsize=size, va="top", color=color, linespacing=1.48,
                 weight="bold" if bold else "normal")
    put(.948, "STARLINK     /     ОРБИТАЛЬНАЯ ДИНАМИКА", 10, True, color=teal)
    put(.901, title, 21, True)
    put(.055, "Модельный прогноз   •   15–25 декабря 2026 г.   •   UTC", 9, color=teal)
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


def collect():
    summary = pd.read_csv(root/"convergence"/f"{base}_{fine}"/"summary.csv")
    missing = {}
    leaders = []
    for r in summary.itertuples():
        k = r.threshold_km
        stats = pd.read_csv(root/"optimized"/fine/f"counts_{k}km.csv")
        stats = stats.sort_values(["episodes","NORAD_CAT_ID"], ascending=[False,True])
        events = pd.read_csv(root/"refined"/fine/f"refined_{k}km.csv")
        assert len(stats) == stats.NORAD_CAT_ID.nunique() == 11147
        assert stats.episodes.sum() == r.fine_episodes and stats.samples.sum() == r.fine_samples
        assert stats.step_s.eq(r.fine_step_s).all()
        assert events.groupby("norad").size().to_dict() == stats.head().set_index("NORAD_CAT_ID").episodes.to_dict()
        assert ((events.entry_s <= events.closest_s) & (events.closest_s <= events.exit_s)).all()
        missing[k] = stats.set_index("NORAD_CAT_ID").missing
        stats.iloc[:,:3].to_csv(out/f"counts_{k}km.csv", index=False,
            header=["NORAD","Число сближений",f"Отсчёты до {k} км включительно (шаг {r.fine_step_s} с)"],
            encoding="utf-8-sig")
        events[["norad","episode","entry_utc","closest_utc","exit_utc","min_km","duration_s"]].to_csv(
            out/f"times_{k}km.csv",index=False, encoding="utf-8-sig",float_format="%.6f",
            header=["NORAD","Эпизод","Вход UTC","Минимум UTC","Выход UTC","Минимум (км)","Длительность (с)"])
        for s in stats.head().itertuples():
            group = events[events.norad == s.NORAD_CAT_ID]
            e = group.loc[group.min_km.idxmin()]
            leaders.append([k,s.NORAD_CAT_ID,s.episodes,num(s.samples),
                            f"{e.min_km:.3f}".replace(".",","), e.closest_utc[8:10]+".12 "+e.closest_utc[11:23]])
    gaps = pd.DataFrame(missing).sort_index()
    gaps = gaps[gaps.max(axis=1)>0]
    gaps.to_csv(out/"missing.csv")
    return summary, leaders, gaps


def report(pdf, summary, leaders, gaps):
    track = Trajectory.load(root/"trajectory.npz")
    orbit = orbital_parameters(track.states[-1])
    assert abs(final_mean_axis_km(track)-6878)<.001 and abs(orbit.altitude_km-498.123)<.001
    fig, t = page(1,"Сближения при подъёме орбиты")
    t(.835,"За 9,59 суток подъёма аппарат 1 520 раз оказался в пределах 25 км\nот спутников Starlink. Это число отдельных эпизодов по всем парам.",12,True)
    t(.751,"Начало   15.12.2026 12:00:00 UTC          Конец   25.12.2026 02:13:04,470 UTC",10)
    table(fig,.705,[["Порог","Шаг, с","Сближения","Отсчёты внутри","Сумма, ч"]]+
          [[f"≤ {r.threshold_km} км",str(r.fine_step_s).replace(".",","),num(r.fine_episodes),
            num(r.fine_samples),f"{r.fine_exposure_s/3600:.2f}".replace(".",",")] for r in summary.itertuples()],
          [.15,.13,.18,.22,.16])
    t(.537,"Сумма равна числу отсчётов, умноженному на шаг. Одновременные пролёты\nразных спутников учитываются отдельно. Пороги вложены, складывать строки нельзя.",9.6)
    ax = fig.add_axes([.16,.258,.735,.202])
    ax.plot(track.times/86400,np.linalg.norm(track.states[:,:3],axis=1)-6378,lw=.38,color=teal)
    ax.axhline(500,ls="--",color=ink,lw=.9)
    ax.set(xlabel="Время от старта, сутки",ylabel="Высота, км",xlim=(0,track.duration_s/86400))
    ax.grid(alpha=.22)
    ax.spines[["top","right"]].set_visible(False)
    t(.175,"Почему график образует полосу",13,True)
    t(.14,"Высота меняется в течение каждого витка. Тягу отключили, когда средняя\nза последний виток большая полуось достигла 6 878 км. В этот момент\nаппарат находился на высоте 498,12 км.",10.5)
    pdf.savefig(fig)
    plt.close(fig)

    fig,t = page(2,"Траектория и проверка модели")
    t(.831,"Начальные условия",14,True,color=teal)
    t(.79,"Масса аппарата 250 кг, постоянная тяга 18 мН направлена по скорости.\nНачальная круговая орбита имеет высоту 400 км при радиусе Земли 6 378 км.\nДля расчёта выбраны наклонение 53°, долгота восходящего узла и аргумент\nшироты 0°. Время старта и ориентация в условии не заданы.",10.5)
    t(.678,"r₀ = (6 778, 0, 0) км     •     v₀ = (0, 4,615100, 6,124445) км/с",11,True)
    t(.62,"Уравнение движения",14,True,color=teal)
    t(.57,r"$\ddot{\mathbf{r}}=-\frac{\mu}{r^3}\mathbf{r}+\frac{\delta}{r^5}\,(x(q-1),\ y(q-1),\ z(q-3))+\frac{F}{m}\frac{\mathbf{v}}{|\mathbf{v}|},\quad q=5z^2/r^2$",14)
    t(.499,"Здесь μ = 398 600,4415 км³/с², δ = 26 332 692 207,2 км⁵/с² уже включает J₂.\nУскорение тяги равно 7,2 · 10⁻⁸ км/с². Интегратор DOP853 выбирает шаг\nадаптивно. Между сохранёнными узлами с интервалом 10 с положение\nаппарата восстанавливается кубическим сплайном.",10.5)
    t(.38,"Орбита в момент отключения тяги",14,True,color=teal)
    table(fig,.33,[["Высота перигея","Высота апогея","Эксцентриситет","Наклонение"],
                  ["488,178 км","502,949 км","0,00107446","52,965°"]],[.21,.2,.23,.2])
    t(.23,"Конечная орбита близка к круговой. Условие 500 км выполнено по средней\nбольшой полуоси. Отдельный манёвр скругления не моделировался.\n\nПри ужесточении допусков время подъёма изменилось на 0,0016 с,\nмаксимальное расхождение положений составило 0,134 м. Относительная\nневязка между работой тяги и приростом энергии составила 2,56 · 10⁻⁹.",10.4)
    pdf.savefig(fig)
    plt.close(fig)

    fig,t = page(3,"Как выбран шаг поиска")
    t(.83,"Каждая непрерывная серия отсчётов с d ≤ D для одного спутника образует\nодин эпизод. Пропущенный прогноз сам по себе не завершает эпизод.\nПри оценке относительной скорости в 16 км/с пересечение диаметра зоны\nзанимает 25, 12,5 и 3,125 с. На исходных сетках это около 10 шагов.\nДля итоговых таблиц шаг уменьшен вдвое.",10.6)
    table(fig,.676,[["Порог","Шаг, с","Эпизоды","Новых","Макс. сдвиг¹"]]+
        [[f"{r.threshold_km} км",f"{r.base_step_s} → {r.fine_step_s}".replace(".",","),
          f"{num(r.base_episodes)} → {num(r.fine_episodes)}",r.new,
          f"{r.max_shift_s:g} с".replace(".",",")] for r in summary.itertuples()],
        [.115,.196,.22,.115,.194])
    t(.516,"¹ Сдвиг времени ближайшего подхода между сетками для совпавших эпизодов.",9)
    t(.469,"Все эпизоды исходной сетки сохранились. Число эпизодов изменилось\nменее чем на 0,1 % для каждого порога. Состав и порядок пятёрок совпали.\nКороткие касательные пролёты могут остаться между отсчётами обеих сеток.",10.6)
    t(.373,"Отбор интервалов",13,True,color=teal)
    t(.332,"Через каждые 180 с вычисляется относительное положение. Интервал\nпропускается, если расстояние до хорды превышает порог с запасом\nAΔt²/8 = 121,5 км. Принята оценка относительного ускорения A = 0,03 км/с².\nПри ошибке SGP4 на границе выполняется проверка на мелкой сетке.",10.5)
    t(.21,"Ограничения прогноза",13,True,color=teal)
    t(.17,"Использован один снимок CelesTrak для 11 147 спутников и SGP4 (WGS72).\nРазличием TEME и инерциальной системы пренебрегли по условию. У девяти\nспутников есть пропуски. Нулевые счётчики для них относятся только к\nдоступным данным. Расчёт не даёт вероятности столкновения.",10.4)
    pdf.savefig(fig)
    plt.close(fig)

    fig,t = page(4,"Пять лидеров для каждого порога")
    t(.838,"Рейтинг определяется числом эпизодов, при равенстве первым идёт меньший\nномер NORAD. Для каждого спутника показан ближайший из его пролётов.\nВсе даты приведены за декабрь 2026 года.",10.5)
    table(fig,.749,[["Км","NORAD","Эпизоды","Отсчёты","Мин., км","Момент минимума, UTC"]]+leaders,
          [.067,.105,.11,.11,.114,.334],.028)
    t(.275,"Как уточнялись моменты",13,True,color=teal)
    t(.235,"Для входа и выхода метод Брента находит корни d²(t) − D² = 0. Между\nсоседями лучшего отсчёта минимизируется d²(t) с повторным расчётом\nобеих позиций. В файлах times_* приведены все 637 записей трёх пятёрок.",10.4)
    t(.14,"Данные и методика",10,True)
    t(.116,"celestrak.org/NORAD/elements/     •     celestrak.org/publications/AIAA/2006-6753/",9)
    pdf.savefig(fig)
    plt.close(fig)


def main():
    out.mkdir(exist_ok=True)
    data = collect()
    with PdfPages(out/"starlink.pdf") as pdf:
        report(pdf,*data)
    with ZipFile(out/"starlink-final.zip","w",ZIP_DEFLATED) as z:
        for path in [out/"starlink.pdf",*out.glob("counts_*csv"),*out.glob("times_*csv"),
                     out/"missing.csv",root/"sgp4"/"errors.csv",root/"figures"/"validation.json",
                     root/"convergence"/f"{base}_{fine}"/"summary.csv"]:
            z.write(path,path.name)
        z.writestr("README.txt","counts — все спутники по убыванию числа эпизодов. times — пятёрки.\n"
                   "Число в имени файла — порог в км. Время UTC. Разделитель CSV — запятая.\n"
                   "missing — число пропущенных отсчётов по порогам в км. errors — ошибки SGP4 "
                   "на отдельной часовой контрольной сетке. summary — сравнение шагов.\n"
                   "validation — проверка траектории. Данные и ограничения описаны в отчёте.")


if __name__ == "__main__":
    main()
