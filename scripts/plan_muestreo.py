"""#6 · Planes de muestreo (n, c) con su curva OC, y qué categorías de MANTA los alcanzan.

Un plan (n, c) revisa n malas y acepta el inspector si pierde c o menos. Todos los planes de la tabla
cumplen el riesgo del cliente: un inspector que pierde el requisito (2 %, o 5 % en el de la v7) pasa
con probabilidad ≤ 5 %. Eso es lo mismo que «la cota unilateral del 95 % queda bajo el requisito»
(`golillas.estadistica`). Lo que cambia entre planes es el riesgo del fabricante: qué tan seguido
rechaza un inspector que sí cumple.

- Demostrar < 2 % perdiendo c = 0 a 5 malas: el 149 es solo el caso c = 0.
- El plan (1.567, 22), que además aprueba con 95 % a un inspector que pierde el 1 %.
- El plan fijo de la v7 (386, 12), que demuestra < 5 %, no < 2 % (#3).

La columna `manta` lista las categorías de MANTA con malas de prueba suficientes para el plan, según
la tabla I del suplementario de MANTA (CVPR 2025), copiada en `data/manta_tabla_I.csv`.

Solo calcula; no lee imágenes. Segundos en CPU:
    python scripts/plan_muestreo.py
Salidas: resultados/planes_muestreo.csv y docs/figuras/plan_oc.png
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import brentq  # noqa: E402

from golillas.estadistica import Plan, cota_superior, n_minimo, p_aceptar, plan  # noqa: E402

RAIZ = Path(__file__).resolve().parents[1]
P_REQ = 0.02
P_TABLA = (0.0025, 0.005, 0.01, 0.015, 0.02, 0.05)
# paleta del repo (experimentos/comun.py), copiada para no importar un script desde otro (#32)
AZUL, NARANJA, AQUA, AMARILLO, GRIS = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#b4b2a9"
TINTA, TINTA2, GRILLA, EJE, SUPERFICIE = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7", "#fcfcfb"


def p_aprueba_95(pl: Plan) -> float:
    """Mayor no detección con la que el inspector todavía pasa el plan con 95 % de probabilidad."""
    f = lambda p: p_aceptar(pl.n, pl.c, p) - 0.95  # noqa: E731
    return float(brentq(f, 1e-9, 0.5)) if f(1e-9) > 0 else 0.0


def planes() -> list[tuple[str, float, Plan]]:
    filas = [(f"demostrar < 2 % perdiendo {c} o menos", P_REQ, Plan(n_minimo(P_REQ, c), c)) for c in range(6)]
    filas.append(("demostrar < 2 % y aprobar al 95 % uno que pierde el 1 %", P_REQ, plan(0.01, P_REQ)))
    filas.append(("plan fijo de la v7: demuestra < 5 %, no < 2 %", 0.05, plan(0.02, 0.05)))
    return filas


def tabla() -> pd.DataFrame:
    manta = pd.read_csv(RAIZ / "data" / "manta_tabla_I.csv").sort_values("test_malas", ascending=False)
    filas = []
    for nombre, req, pl in planes():
        alcanzan = manta[manta.test_malas >= pl.n]
        filas.append(dict(plan=nombre, n=pl.n, c=pl.c, requisito=req, cota_unilateral_95=cota_superior(pl.c, pl.n),
                          riesgo_cliente=pl.riesgo_cliente(req), aprueba_al_95_hasta=p_aprueba_95(pl),
                          **{f"p_aceptar_{p:.2%}".replace(".", ","): float(p_aceptar(pl.n, pl.c, p)) for p in P_TABLA},
                          manta=" ".join(f"{r.categoria}({r.test_malas})" for r in alcanzan.itertuples())))
    return pd.DataFrame(filas)


def figura(T: pd.DataFrame):
    plt.rcParams.update({"figure.facecolor": SUPERFICIE, "axes.facecolor": SUPERFICIE, "savefig.facecolor": SUPERFICIE,
                         "axes.edgecolor": EJE, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": GRILLA, "grid.linewidth": 0.6, "axes.axisbelow": True,
                         "font.size": 10, "axes.titlesize": 11, "axes.titlelocation": "left",
                         "axes.labelcolor": TINTA2, "xtick.color": TINTA2, "ytick.color": TINTA2, "text.color": TINTA,
                         "legend.frameon": False, "savefig.dpi": 150, "savefig.bbox": "tight"})
    elegidos = [(0, NARANJA, "-"), (2, AMARILLO, "-"), (5, AQUA, "-"), (6, AZUL, "-"), (7, GRIS, "--")]
    p = np.linspace(0, 0.06, 601)
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    for i, color, ls in elegidos:
        r = T.iloc[i]
        n = f"{int(r.n):,}".replace(",", ".")
        nota = "  (v7: demuestra < 5 %)" if i == 7 else ""
        ax.plot(p * 100, p_aceptar(int(r.n), int(r.c), p) * 100, color=color, ls=ls, lw=1.8,
                label=f"n = {n}, c = {int(r.c)}{nota}")
    ax.axvline(2, color=TINTA2, lw=0.8)
    ax.axhline(5, color=TINTA2, lw=0.6, ls=":")
    ax.text(2.08, 45, "requisito: 2 %", color=TINTA2, fontsize=9)
    ax.text(4.6, 7, "riesgo del cliente: 5 %", color=TINTA2, fontsize=9)
    ax.set_xlabel("No detección real del inspector (%)")
    ax.set_ylabel("Probabilidad de pasar el plan (%)")
    ax.set_xlim(0, 6)
    ax.set_ylim(0, 101)
    ax.set_title("Curva OC: todos los planes de 2 % dejan pasar ≤ 5 % de los inspectores que pierden el 2 %;\n"
                 "cuantas más malas, más seguido aprueban a uno que sí cumple", fontsize=10)
    ax.legend(loc="upper right", fontsize=9)
    fig.savefig(RAIZ / "docs" / "figuras" / "plan_oc.png")
    plt.close(fig)


def main():
    T = tabla()
    T.to_csv(RAIZ / "resultados" / "planes_muestreo.csv", index=False)
    figura(T)
    with pd.option_context("display.width", 200, "display.max_colwidth", 60):
        print(T[["plan", "n", "c", "cota_unilateral_95", "riesgo_cliente", "aprueba_al_95_hasta", "manta"]]
              .round(4).to_string(index=False))


if __name__ == "__main__":
    main()
