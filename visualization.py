"""Проверки модели, статические графики и автономная 3D-сцена."""
import json

import numpy as np
import plotly.graph_objects as go
from matplotlib.figure import Figure
from scipy.ndimage import uniform_filter1d

import config as cfg
from validation import experiments, series

INK, BLUE, ORANGE = "#142e47", "#007779", "#cb5429"


def canvas(rows, title, subtitle):
    fig = Figure(figsize=(13, 2.45 * rows + 1.4), facecolor="white")
    axes = fig.subplots(rows, 2)
    fig.subplots_adjust(left=.085, right=.97, top=1 - 1.25 / fig.get_figheight(),
                        bottom=.65 / fig.get_figheight(), hspace=.58, wspace=.23)
    fig.text(.085, .99, title, size=20, color=INK, weight="bold", va="top")
    fig.text(.085, 1 - .45 / fig.get_figheight(), subtitle, size=11, color=INK, va="top")
    for ax in axes.flat:
        ax.set_axisbelow(True)
        ax.grid(color="#dce6ec", linewidth=.7)
        ax.spines[:].set_visible(False)
        ax.tick_params(colors=INK, length=0, pad=5)
        ax.margins(x=0, y=.09)
        ax.ticklabel_format(useOffset=False)
    return fig, axes


def ascent_plot(track):
    data = series(track.states)
    days = track.times / 86400
    hours = (track.times - track.duration_s) / 3600
    last = hours >= -3
    fig, axes = canvas(5, "Подъём орбиты с малой тягой",
                       "Слева — весь подъём и скользящее среднее за 94 мин. Справа — последние три часа.")
    width = round(94 * 60 / np.median(np.diff(track.times)))
    inner = slice(width // 2, -width // 2)
    for (left, right), key, label in zip(axes, ["altitude", "speed", "axis", "ecc", "perigee"],
            ["Высота, км", "Скорость, км/с", "Большая полуось, км",
             "Эксцентриситет", "Высоты перигея и апогея, км"]):
        left.set_title(label, loc="left", color=INK, weight="bold")
        right.set_title(label, loc="left", color=INK)
        for field, color in [(key, BLUE)] + ([("apogee", ORANGE)] if key == "perigee" else []):
            y = data[field]
            left.plot(days, y, color=color, alpha=.24, lw=.6)
            left.plot(days[inner], uniform_filter1d(y, width)[inner], color=color, lw=1.6)
            right.plot(hours[last], y[last], color=color, lw=1.6,
                       label="Апогей" if field == "apogee" else "Перигей")
    axes[-1, 1].legend(ncol=2, frameon=False, loc="lower left", bbox_to_anchor=(.54, 1))
    axes[-1, 0].set_xlabel("Время от старта, сутки")
    axes[-1, 1].set_xlabel("Время относительно конца подъёма, ч")
    return fig


def control_plot(central, oblate):
    fig, axes = canvas(2, "Контрольные орбиты без тяги",
                       "Слева — центральное поле. Справа — поле Земли с поправкой J₂.")
    c, j = series(central.states), series(oblate.states)
    for ax, track, y, label, color in [
        (axes[0, 0], central, (c["altitude"] - c["altitude"][0]) * 1e6, "Изменение высоты, мм", BLUE),
        (axes[0, 1], oblate, j["altitude"], "Высота, км", ORANGE),
        (axes[1, 0], central, (c["energy"] / c["energy"][0] - 1) * 1e12,
         "Относительное изменение энергии, ×10⁻¹²", BLUE),
        (axes[1, 1], oblate, j["node"] - j["node"][0], "Смещение восходящего узла, °", ORANGE),
    ]:
        ax.plot(track.times / 3600, y, lw=1, color=color)
        ax.set_title(label, loc="left", color=INK, weight="bold")
        ax.set_xticks(range(0, 25, 3))
    for ax in axes[1]:
        ax.set_xlabel("Время от старта, ч")
    return fig


def orbit_scene(track):
    fig = go.Figure()
    lon, lat = np.meshgrid(np.linspace(0, 2*np.pi, 100), np.linspace(-np.pi/2, np.pi/2, 60))
    radius = cfg.EARTH_RADIUS_KM
    fig.add_surface(x=radius*np.cos(lat)*np.cos(lon), y=radius*np.cos(lat)*np.sin(lon),
                    z=radius*np.sin(lat), colorscale=[[0, "#123452"], [1, "#5097ae"]],
                    showscale=False, hoverinfo="skip", name="Земля", showlegend=True)
    t = track.times
    for name, mask, color in [
        ("Первые 95 мин", t <= 5700, "#ffb13b"),
        ("Середина подъёма", abs(t - track.duration_s/2) <= 2850, "#8644d1"),
        ("Последние 95 мин", t >= track.duration_s - 5700, "#e23f56"),
        ("Вся траектория", t >= 0, "#138a87"),
    ]:
        xyz = track.states[mask, :3]
        fig.add_scatter3d(x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2], mode="lines", name=name,
                          visible="legendonly" if name == "Вся траектория" else True,
                          line=dict(color=color, width=2 if name == "Вся траектория" else 5),
                          customdata=np.column_stack([t[mask]/86400, np.linalg.norm(xyz, axis=1)-radius]),
                          hovertemplate="%{customdata[0]:.4f} сут. от старта<br>Высота %{customdata[1]:.2f} км")
    fig.update_layout(title="Подъём орбиты · выберите участки траектории в легенде",
                      scene=dict(aspectmode="data", xaxis_title="X, км", yaxis_title="Y, км",
                                 zaxis_title="Z, км", camera=dict(eye=dict(x=1.2, y=.9, z=1.1))),
                      margin=dict(l=0, r=0, b=0, t=70), font=dict(color=INK))
    return fig


def main():
    out = cfg.RESULTS_DIR / "figures"
    out.mkdir(parents=True, exist_ok=True)
    central, oblate, ascent, metrics = experiments()
    ascent_plot(ascent).savefig(out / "ascent.png", dpi=150)
    control_plot(central, oblate).savefig(out / "controls.png", dpi=150)
    orbit_scene(ascent).write_html(out / "orbit.html", include_plotlyjs=True)
    report = json.dumps(metrics, indent=2, allow_nan=False)
    (out / "validation.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
