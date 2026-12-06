"""C2b de la v7 (ADR 0023): modelo jerárquico beta-binomial con «assurance» para el piloto de un tipo nuevo.

Para cada método de e13: las malas perdidas de cada set siguen una binomial con su propia tasa θ_j, y
las tasas salen de una misma Beta(α, β). Es el modelo de BDA3, sección 5.3 (el ejemplo de las ratas),
con el prior p(α, β) ∝ (α + β)^(−5/2) (ecuación 5.9). La posterior de (α, β) se calcula en una grilla
sobre (log(α/β), log(α + β)) con el jacobiano de la ecuación 5.10, sin MCMC.

Sets (fijados en el ADR 0023): MANTA roja y amarillo-verde (`e13_metodos_puntajes.csv`), saksit, Edge
Impulse y Washer Classifier (`e13_informa.csv`), con el umbral de e13 sin cambiar. La clásica no aplica
en Edge Impulse (e13 la marcó «no aplica»), así que sus modelos tienen 4 sets.

Salidas:
1. Control de la grilla: masa en los bordes (franja del 5 % exterior de cada eje); sobre 1 %, la
   posterior no se concentra.
2. Chequeo predictivo (BDA3, 6.3): 4.000 réplicas por set con su misma θ_j; también con una θ nueva de
   la población, como lectura secundaria. No calza si P(y_rep ≥ y) o P(y_rep ≤ y) baja de 2,5 %.
3. Tipo nuevo: P(θ_nuevo < 2 %), exacta en la grilla, y la predictiva de θ_nuevo.
4. Assurance: para n = 10, 20, … 500 malas de un tipo nuevo se simulan 4.000 pilotos (θ de la
   predictiva, perdidas binomiales). El piloto sale bien si P(θ < 2 % | los sets y el piloto) ≥ 95 %;
   esa posterior se calcula en la grilla, que se actualiza también con el piloto. Como P(θ < 2 % | y) baja
   cuando y sube (razón de verosimilitud monótona de la binomial), basta encontrar la mayor y que sale
   bien para cada n.

Escribe `resultados/v7_c2b_sets.csv`, `resultados/v7_c2b_metodos.csv`, `resultados/v7_c2b_assurance.csv`
y `docs/figuras/v7_c2b_jerarquico.png`. Corre en norea (CPU):
    python scripts/v7_c2b_jerarquico.py
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from golillas import paleta as pod  # noqa: E402
from golillas.jerarquico import SETS, analizar, perdidas  # noqa: E402
from golillas.pod import METODOS, RES  # noqa: E402


def figura(S: pd.DataFrame, M: pd.DataFrame, A: pd.DataFrame) -> None:
    plt.rcParams.update({
        "figure.facecolor": pod.SUPERFICIE, "axes.facecolor": pod.SUPERFICIE, "savefig.facecolor": pod.SUPERFICIE,
        "axes.edgecolor": pod.EJE, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": pod.GRILLA, "grid.linewidth": 0.6, "axes.axisbelow": True, "font.size": 9,
        "axes.titlelocation": "left", "axes.labelcolor": pod.TINTA2, "xtick.color": pod.TINTA2,
        "ytick.color": pod.TINTA2, "text.color": pod.TINTA, "savefig.dpi": 150, "savefig.bbox": "tight",
    })
    fig, axs = plt.subplots(1, 2, figsize=(15, 4.8), gridspec_kw=dict(width_ratios=[1.3, 1]))
    ax = axs[0]
    marcas = dict(zip(SETS, ("o", "s", "^", "D", "v")))
    for i, metodo in enumerate(METODOS):
        yb = -i
        m = M[M.metodo == metodo].iloc[0]
        ax.plot([100 * m.theta_nuevo_lo, 100 * m.theta_nuevo_hi], [yb, yb], color=pod.AZUL, lw=6, alpha=0.25,
                solid_capstyle="butt")
        ax.plot(100 * m.theta_nuevo_mediana, yb, "|", color=pod.AZUL, ms=14, mew=2)
        for _, r in S[S.metodo == metodo].iterrows():
            ax.plot(100 * r.tasa, yb, marcas[r.conjunto], color=pod.TINTA2 if r.calza else pod.NARANJA, ms=5,
                    mfc="none", mew=1.2)
        ax.text(101, yb, f"P(θ < 2 %) = {m.p_theta_nuevo_bajo_2:.2f}".replace(".", ","), va="center", fontsize=8)
    ax.axvline(2, color=pod.TINTA2, lw=0.8, ls=":")
    ax.set_yticks(-np.arange(len(METODOS)), METODOS)
    ax.set_xlim(-2, 102)
    ax.set_xlabel("malas perdidas (%)")
    for c, mk in marcas.items():
        ax.plot([], [], mk, color=pod.TINTA2, mfc="none", label=SETS[c])
    ax.plot([], [], color=pod.AZUL, lw=6, alpha=0.25, label="tipo nuevo: 90 % de la predictiva")
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.45, -0.13), ncol=3)
    ax.set_title("Pérdidas en cada set y lo que se espera de un tipo nuevo", fontsize=10)
    ax = axs[1]
    finales = {}
    for metodo in METODOS:
        a = A[A.metodo == metodo]
        color = pod.NARANJA if metodo.startswith("clasica") else pod.AZUL
        ax.plot(a.n, 100 * a.assurance, color=color, lw=1.4)
        finales[metodo] = 100 * a.assurance.iloc[-1]
    altos = sorted((m for m in finales if finales[m] >= 5), key=finales.get, reverse=True)
    for k, metodo in enumerate(altos):  # etiquetas separadas para que no se encimen
        ax.text(508, finales[altos[0]] + 3 - 4.5 * k, f"{metodo} ({finales[metodo]:.0f} %)", fontsize=7.5,
                color=pod.AZUL, va="center")
    bajos = [m for m in METODOS if m not in altos]
    ax.text(300, max(finales[m] for m in bajos) + 2.5, ", ".join(bajos) + ": bajo 3 %", fontsize=7.5,
            color=pod.TINTA2, ha="center", va="bottom")
    for nivel in (50, 80):
        ax.axhline(nivel, color=pod.TINTA2, lw=0.7, ls=":")
    ax.set_xlim(0, 640)
    ax.set_ylim(0, 100)
    ax.set_xlabel("malas del piloto en el tipo nuevo")
    ax.set_ylabel("pilotos que salen bien (%)")
    ax.set_title("Assurance: P(θ < 2 %) ≥ 95 % al terminar el piloto", fontsize=10)
    fig.suptitle("C2b · Modelo jerárquico beta-binomial (BDA3, 5.3) con los 5 sets de golillas reales; la clásica, "
                 "con 4 (no aplica en Edge Impulse). Marca naranja: el set no calza con el modelo (chequeo predictivo)",
                 x=0.01, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(pod.FIG / "v7_c2b_jerarquico.png")
    plt.close(fig)


def main() -> None:
    d = perdidas()
    rng = np.random.default_rng(0)
    S, M, A = [], [], []
    for metodo in METODOS:
        s, m, a = analizar(metodo, d, rng)
        S += s
        M.append(m)
        A += a
    S, M, A = pd.DataFrame(S), pd.DataFrame(M), pd.DataFrame(A)
    S.to_csv(RES / "v7_c2b_sets.csv", index=False, float_format="%.6g")
    M.to_csv(RES / "v7_c2b_metodos.csv", index=False, float_format="%.6g")
    A.to_csv(RES / "v7_c2b_assurance.csv", index=False, float_format="%.6g")
    figura(S, M, A)
    pd.set_option("display.width", 250)
    print(d.pivot_table(index="metodo", columns="conjunto", values="perdidas").to_string())
    print(M.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    print(S[["metodo", "conjunto", "perdidas", "n", "theta_media", "calza", "calza_como_nuevo"]].to_string(index=False))


if __name__ == "__main__":
    main()
