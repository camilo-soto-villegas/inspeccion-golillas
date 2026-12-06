"""C1 de la v7 (ADR 0023): curva POD «hit/miss» del MIL-HDBK-1823A con las malas de MANTA.

Para cada método de e13 y cada golilla de MANTA, ajusta por máxima verosimilitud una regresión
logística de «detectada o no» (detectada = e13 la retiró con su umbral conformal) sobre el logaritmo
del tamaño del defecto, y entrega a50, a90 y a90/95. Solo informa: no recalibra umbrales ni elige
método.

Entradas (ya en el repo): `resultados/v7_c1_areas.csv` (de `scripts/v7_c1_areas.py`, corrido donde
están las máscaras) y `resultados/e13_metodos_puntajes.csv`.

Lo que fija el ADR 0023 y cómo se hace aquí:
- Tamaño «a» = área de la máscara en la vista donde es más grande (`a_max`); el área total en las 5
  vistas (`a_total`) va como lectura secundaria.
- Modelo: logit(POD) = b0 + b1 · log(a). a_p = exp((logit(p) − b0) / b1).
- a90/95 con razón de verosimilitud. El handbook (apéndice G) arma la cota como la envolvente de las
  curvas cuyos parámetros quedan dentro del contorno de verosimilitud del 95 %, sin escribir el valor
  crítico. Aquí: perfil de verosimilitud de log(a90) con χ²₁(0,90) = 2,706, que es la cota unilateral
  del 95 % de una sola cantidad. Como sensibilidad se informa también el contorno conjunto de los dos
  parámetros, χ²₂(0,95) = 5,991. Si la cota no cierra por arriba, a90/95 es infinito.
- Pendiente: prueba de razón de verosimilitud contra el modelo sin tamaño (bilateral, 1 grado de
  libertad). Hay curva POD solo si b1 > 0 y p < 0,05.
- Sin ajuste posible: detecta todas o ninguna, o el tamaño separa por completo las detectadas de las
  perdidas (la máxima verosimilitud no existe).
- Diagnósticos: deviance con el área sin logaritmo, y prueba de mezcla de tipos de defecto que agrega
  el grupo (`fragmentation`, `stain`, `scratch`, `multi_anomalies` y «otros») como factor. Si un grupo
  queda todo detectado o todo perdido, su coeficiente se va al infinito: la prueba usa el supremo de la
  verosimilitud, que es finito, y se marca.
- Lectura: si a90/95 queda sobre el defecto más grande, «no alcanza el 90 % en el rango medido»; y
  qué fracción de las malas tiene un defecto de a90/95 o más (las que el inspector asegura).

Exploratorio, fuera del pre-registro: la clásica mira solo la vista 0 (`golillas/tipos/manta_*.json`),
así que se cuenta cuántas malas tienen el defecto fuera de esa vista y cuántas de ellas detecta.

Salidas: `resultados/v7_c1_pod.csv`, `resultados/v7_c1_banda.csv` (curva y cota inferior para la
figura), `resultados/v7_c1_clasica_vista0.csv` y `docs/figuras/v7_c1_pod.png`. Corre en segundos:
    python scripts/v7_c1_pod.py
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.special import expit  # noqa: E402

from golillas.paleta import AZUL, EJE, FIG, GRILLA, GRIS, NARANJA, SUPERFICIE, TINTA, TINTA2  # noqa: E402
from golillas.pod import (  # noqa: E402
    CONJUNTOS,
    METODOS,
    RES,
    VISTA_PX,
    ajustar,
    banda,
    curva_pod,
    datos,
    miles,
)


def main() -> None:
    d = datos()
    P, B, V = [], [], []
    for conjunto in CONJUNTOS:
        for metodo in METODOS:
            s = d[(d.conjunto == conjunto) & (d.metodo == metodo)].sort_values("pieza")
            y = s.retira.to_numpy(float)
            for medida in ("a_max", "a_total"):
                area = s[medida].to_numpy(float)
                f = curva_pod(np.log(area), y, area, s.grupo.to_numpy())
                P.append(dict(conjunto=conjunto, metodo=metodo, medida=medida) | f)
                if medida == "a_max" and f.get("b1", 0) > 0:
                    _, l1 = ajustar(np.c_[np.ones(len(y)), np.log(area)], y)
                    B.append(banda(np.log(area), y, f["b0"], f["b1"], l1).assign(conjunto=conjunto, metodo=metodo))
            if metodo.startswith("clasica"):
                fuera = s.a_v0 == 0
                V.append(dict(conjunto=conjunto, metodo=metodo, malas=len(s), fuera_de_vista0=int(fuera.sum()),
                              detectadas_fuera=int(s.retira[fuera].sum()), dentro=int((~fuera).sum()),
                              detectadas_dentro=int(s.retira[~fuera].sum())))
    P, B, V = pd.DataFrame(P), pd.concat(B, ignore_index=True), pd.DataFrame(V)
    P.to_csv(RES / "v7_c1_pod.csv", index=False, float_format="%.6g")
    B.to_csv(RES / "v7_c1_banda.csv", index=False, float_format="%.6g")
    V.to_csv(RES / "v7_c1_clasica_vista0.csv", index=False)
    figura(d, P, B)
    pd.set_option("display.width", 250)
    cols = ["conjunto", "metodo", "detectadas", "b1", "p_pendiente", "a50", "a90", "a90_95", "a90_95_conjunto",
            "area_max", "frac_aseguradas", "p_mezcla", "grupos_separados", "delta_dev_lineal_menos_log", "estado"]
    print(P[P.medida == "a_max"][cols].to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    print(P[P.medida == "a_max"][["conjunto", "metodo", "lectura"]].to_string(index=False))
    print(P[P.medida == "a_total"][cols].to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    print(V.to_string(index=False))


def figura(d: pd.DataFrame, P: pd.DataFrame, B: pd.DataFrame) -> None:
    plt.rcParams.update({
        "figure.facecolor": SUPERFICIE, "axes.facecolor": SUPERFICIE, "savefig.facecolor": SUPERFICIE,
        "axes.edgecolor": EJE, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": GRILLA, "grid.linewidth": 0.6, "axes.axisbelow": True, "font.size": 9,
        "axes.titlesize": 10, "axes.titlelocation": "left", "axes.labelcolor": TINTA2, "xtick.color": TINTA2,
        "ytick.color": TINTA2, "text.color": TINTA, "savefig.dpi": 150, "savefig.bbox": "tight",
    })
    fig, axs = plt.subplots(2, len(METODOS), figsize=(17, 7), sharex=True, sharey=True)
    rng = np.random.default_rng(0)  # solo para separar los puntos en la vertical
    xs = np.geomspace(20, VISTA_PX, 300)
    for i, conjunto in enumerate(CONJUNTOS):
        for j, metodo in enumerate(METODOS):
            ax = axs[i, j]
            s = d[(d.conjunto == conjunto) & (d.metodo == metodo)]
            f = P[(P.conjunto == conjunto) & (P.metodo == metodo) & (P.medida == "a_max")].iloc[0]
            a, y = s.a_max.to_numpy(float), s.retira.to_numpy(float)
            ax.scatter(a, y + rng.uniform(-0.035, 0.035, len(y)), s=9, color=GRIS, alpha=0.8, lw=0, zorder=2)
            ax.axvspan(a.max(), VISTA_PX, color=GRILLA, alpha=0.5, lw=0, zorder=0)  # fuera del rango medido
            ax.axhline(0.9, color=TINTA2, lw=0.7, ls=":")
            curva = f.estado == "curva"
            if f.get("b1", 0) > 0:
                ax.plot(xs, expit(f.b0 + f.b1 * np.log(xs)), color=AZUL if curva else GRIS, lw=1.8, zorder=3)
            if curva:
                b = B[(B.conjunto == conjunto) & (B.metodo == metodo)]
                ax.plot(b.a_p_95, b.p, color=AZUL, lw=1, ls="--", zorder=3)
                if f.a90_95 <= a.max():
                    ax.axvline(f.a90_95, color=NARANJA, lw=1.4, zorder=4)
                    txt = f"a90/95 = {miles(f.a90_95)} px (asegura {f.frac_aseguradas:.0%})".replace("%", " %")
                else:
                    txt = "no llega al 90 % en el rango"
            else:
                txt = "sin curva POD" + (f" (pendiente p = {f.p_pendiente:.2f})".replace(".", ",")
                                         if "p_pendiente" in f and np.isfinite(f.p_pendiente) else "")
            ax.set_title(f"{metodo} · detecta {int(y.sum())}/{len(y)}\n{txt}", fontsize=9)
            ax.set_xscale("log")
            ax.set_xlim(20, VISTA_PX)
            ax.set_ylim(-0.08, 1.08)
            ax.set_yticks([0, 0.5, 0.9, 1], ["0", "0,5", "0,9", "1"])
            if j == 0:
                ax.set_ylabel(f"{CONJUNTOS[conjunto]}\nprob. de detección")
            if i == 1:
                ax.set_xlabel("área del defecto (px, vista mayor)")
    fig.suptitle("C1 · Curva POD hit/miss (MIL-HDBK-1823A) con las malas de MANTA, umbral de e13 sin cambiar\n"
                 "Azul: ajuste logit sobre log(área); discontinua: cota inferior del 95 %; naranja: a90/95. "
                 "Puntos: malas (arriba detectadas, abajo perdidas). Gris: sobre el defecto más grande, hasta "
                 "una vista entera. Todas las curvas mezclan tipos de defecto (p < 0,05).",
                 x=0.01, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(FIG / "v7_c1_pod.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
