"""
La ventana de GRÁFICAS: cómo va aprendiendo cada robotcito, por separado.
Se abre sola con entrenar.py (o: py graficas.py).
"""
import json
import os
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from escenario import COLORES, NOMBRES

N_ROBOTS = 6
FASES = ["Pararse", "Equilibrio", "Agarrar", "Lanzar", "Moñona"]

fig, ejes = plt.subplots(2, 2, figsize=(12, 7.5))
fig.canvas.manager.set_window_title("Gráficas del entrenamiento - Patio de tejo El Bocín")
(ax_fase, ax_dist), (ax_tasa, ax_info) = ejes


def leer(i):
    try:
        if os.path.exists(f"estado_{i}.json"):
            with open(f"estado_{i}.json") as f:
                return json.load(f)
    except Exception:
        pass
    return None


def dibujar(_):
    estados = [leer(i) for i in range(N_ROBOTS)]
    for ax in (ax_fase, ax_dist, ax_tasa, ax_info):
        ax.clear()
    for i, e in enumerate(estados):
        if not e or not e.get("historia"):
            continue
        h = e["historia"]
        t = [f[4] for f in h]
        c = COLORES[i % len(COLORES)]
        nivel = [f[1] + (0.9 * f[5] if f[1] == 0 and len(f) > 5 else 0) for f in h]
        ax_fase.step(t, nivel, where="post", color=c, linewidth=2.5, label=NOMBRES[i])
        tl = [f[4] for f in h if f[1] >= 3]
        dl = [f[2] if f[1] == 3 else 18.5 for f in h if f[1] >= 3]
        if tl:
            ax_dist.plot(tl, dl, color=c, linewidth=2.5)
        ax_tasa.plot(t, [100 * f[3] for f in h], color=c, linewidth=1.5)

    ax_fase.set_title("¿En qué fase va cada robot?")
    ax_fase.set_yticks(range(2, 5))
    ax_fase.set_yticklabels(FASES[2:])
    ax_fase.set_ylim(1.7, 4.3)
    if any(e and e.get("historia") for e in estados):
        ax_fase.legend(loc="lower right", fontsize=9)
    ax_dist.set_title("Distancia de su cancha (fase Lanzar)")
    ax_dist.set_ylabel("metros")
    ax_dist.axhline(18.5, color="gray", linestyle="--")
    ax_dist.set_ylim(0, 20)
    ax_tasa.set_title("% de intentos exitosos en su fase actual")
    ax_tasa.set_ylim(0, 100)
    for ax in (ax_fase, ax_dist, ax_tasa):
        ax.set_xlabel("minutos de entrenamiento")
        ax.grid(alpha=0.3)

    ax_info.axis("off")
    ax_info.set_title("Resumen", fontweight="bold")
    cols = ["Robot", "Fase", "Minutos", "Lanzamientos", "Moñonas"]
    xs = [0.0, 0.17, 0.38, 0.56, 0.84]
    for k, nombre in enumerate(cols):
        ax_info.text(xs[k], 0.92, nombre, fontweight="bold", transform=ax_info.transAxes)
    for i, e in enumerate(estados):
        y = 0.8 - i * 0.12
        ax_info.text(xs[0], y, NOMBRES[i], color=COLORES[i % len(COLORES)], fontweight="bold",
                     transform=ax_info.transAxes)
        if not e:
            ax_info.text(xs[1], y, "esperando...", transform=ax_info.transAxes)
            continue
        valores = [FASES[e["fase"]], f"{e.get('segundos', 0) / 60:.1f}",
                   f"{e.get('lanzamientos', 0):,}".replace(",", "."), str(e.get("mononas", 0))]
        for k, v in enumerate(valores):
            ax_info.text(xs[k + 1], y, v, transform=ax_info.transAxes)
    fig.tight_layout()


animacion = FuncAnimation(fig, dibujar, interval=2000, cache_frame_data=False)
dibujar(0)
plt.show()
