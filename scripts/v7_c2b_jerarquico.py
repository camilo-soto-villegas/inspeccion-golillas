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

import importlib.util
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.special import betainc, betaln, expit  # noqa: E402

RAIZ = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("v7_c1_pod", RAIZ / "scripts" / "v7_c1_pod.py")
pod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pod)  # paleta, métodos y rutas

SETS = {"manta_red_washer": "MANTA roja", "manta_yellow_green_washer": "MANTA amarillo-verde",
        "roboflow_saksit_metal_washer": "saksit", "edge_impulse": "Edge Impulse",
        "roboflow_washer_classifier": "Washer Classifier"}
U_RANGO, V_RANGO, PUNTOS = (-8.0, 4.0), (-3.0, 10.0), 500  # log(α/β), log(α+β)
BORDE, MASA_BORDE = 0.05, 0.01
META, CONFIANZA = 0.02, 0.95
REPLICAS = SIMULACIONES = 4000
N_PILOTO = np.arange(10, 501, 10)


def perdidas() -> pd.DataFrame:
    pun = pd.read_csv(pod.RES / "e13_metodos_puntajes.csv")
    m = pun[pun.mala].groupby(["conjunto", "metodo"]).agg(n=("retira", "size"), detectadas=("retira", "sum"))
    m = m.reset_index()
    inf = pd.read_csv(pod.RES / "e13_informa.csv")
    inf = inf[inf.conjunto.isin(SETS) & inf.aplica.astype(bool) & inf.n_malas.notna()]
    inf = inf.rename(columns={"n_malas": "n", "malas": "detectadas"})[["conjunto", "metodo", "n", "detectadas"]]
    d = pd.concat([m, inf], ignore_index=True)
    d = d[d.metodo.isin(pod.METODOS)].astype({"n": int, "detectadas": int})
    d["perdidas"] = d.n - d.detectadas
    return d


class Grilla:
    """Posterior de (α, β) en una grilla de (log(α/β), log(α + β)) (BDA3, 5.3)."""

    def __init__(self, y: np.ndarray, n: np.ndarray):
        self.du = (U_RANGO[1] - U_RANGO[0]) / (PUNTOS - 1)
        self.dv = (V_RANGO[1] - V_RANGO[0]) / (PUNTOS - 1)
        u, v = np.meshgrid(np.linspace(*U_RANGO, PUNTOS), np.linspace(*V_RANGO, PUNTOS), indexing="ij")
        self.u, self.v = u.ravel(), v.ravel()
        self.a, self.b = np.exp(self.v) * expit(self.u), np.exp(self.v) * expit(-self.u)
        lp = np.log(self.a) + np.log(self.b) - 2.5 * np.log(self.a + self.b)  # prior 5.9 por el jacobiano 5.10
        for yj, nj in zip(y, n):
            lp += betaln(self.a + yj, self.b + nj - yj) - betaln(self.a, self.b)
        self.w = np.exp(lp - lp.max())
        self.w /= self.w.sum()
        cerca_u = (self.u < U_RANGO[0] + BORDE * np.ptp(U_RANGO)) | (self.u > U_RANGO[1] - BORDE * np.ptp(U_RANGO))
        cerca_v = (self.v < V_RANGO[0] + BORDE * np.ptp(V_RANGO)) | (self.v > V_RANGO[1] - BORDE * np.ptp(V_RANGO))
        self.masa_borde = float(self.w[cerca_u | cerca_v].sum())
        self.vivas = self.w > 1e-12 * self.w.max()  # celdas que importan, para acelerar la assurance

    def sacar(self, k: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        """k pares (α, β) de la posterior: celda según su masa y un salto uniforme dentro de ella."""
        i = rng.choice(len(self.w), size=k, p=self.w)
        u = self.u[i] + rng.uniform(-0.5, 0.5, k) * self.du
        v = self.v[i] + rng.uniform(-0.5, 0.5, k) * self.dv
        return np.exp(v) * expit(u), np.exp(v) * expit(-u)

    def p_bajo(self, y: int, n: int) -> float:
        """P(θ < META | sets, y perdidas de n en el piloto), con la grilla actualizada por el piloto."""
        a, b, w = self.a[self.vivas], self.b[self.vivas], self.w[self.vivas]
        lw = np.log(w) + betaln(a + y, b + n - y) - betaln(a, b)
        w2 = np.exp(lw - lw.max())
        return float((w2 * betainc(a + y, b + n - y, META)).sum() / w2.sum())

    def y_maxima(self, n: int) -> int:
        """Mayor número de perdidas con el que el piloto de n malas sale bien (−1 si ni con 0)."""
        y = -1
        while y + 1 <= n and self.p_bajo(y + 1, n) >= CONFIANZA:
            y += 1
        return y


def analizar(metodo: str, d: pd.DataFrame, rng: np.random.Generator) -> tuple[list, dict, list]:
    s = d[d.metodo == metodo].set_index("conjunto").loc[[c for c in SETS if c in set(d[d.metodo == metodo].conjunto)]]
    y, n = s.perdidas.to_numpy(), s.n.to_numpy()
    g = Grilla(y, n)
    a, b = g.sacar(REPLICAS, rng)
    filas_sets = []
    for j, conjunto in enumerate(s.index):
        th = rng.beta(a + y[j], b + n[j] - y[j])
        rep = rng.binomial(n[j], th)
        rep_nueva = rng.binomial(n[j], rng.beta(a, b))
        p_alto, p_bajo = float((rep >= y[j]).mean()), float((rep <= y[j]).mean())
        q_alto, q_bajo = float((rep_nueva >= y[j]).mean()), float((rep_nueva <= y[j]).mean())
        filas_sets.append(dict(metodo=metodo, conjunto=conjunto, n=int(n[j]), perdidas=int(y[j]),
                               tasa=y[j] / n[j], theta_media=float(th.mean()), theta_lo=float(np.quantile(th, 0.05)),
                               theta_hi=float(np.quantile(th, 0.95)), p_rep_mayor=p_alto, p_rep_menor=p_bajo,
                               calza=min(p_alto, p_bajo) >= 0.025, p_nueva_mayor=q_alto, p_nueva_menor=q_bajo,
                               calza_como_nuevo=min(q_alto, q_bajo) >= 0.025))
    th_nuevo = rng.beta(a, b)
    p_meta = float((g.w * betainc(g.a, g.b, META)).sum())
    asg = []
    for npil in N_PILOTO:
        a2, b2 = g.sacar(SIMULACIONES, rng)
        yy = rng.binomial(npil, rng.beta(a2, b2))
        ymax = g.y_maxima(int(npil))
        asg.append(dict(metodo=metodo, n=int(npil), y_maxima=ymax, assurance=float((yy <= ymax).mean())))
    A = pd.DataFrame(asg)

    def primero(nivel: float) -> float:
        ok = A[A.assurance >= nivel]
        return float(ok.n.iloc[0]) if len(ok) else np.nan

    fila = dict(metodo=metodo, sets=len(s), malas=int(n.sum()), perdidas=int(y.sum()), masa_borde=g.masa_borde,
                aprende=g.masa_borde <= MASA_BORDE, p_theta_nuevo_bajo_2=p_meta,
                theta_nuevo_mediana=float(np.median(th_nuevo)), theta_nuevo_lo=float(np.quantile(th_nuevo, 0.05)),
                theta_nuevo_hi=float(np.quantile(th_nuevo, 0.95)), assurance_500=float(A.assurance.iloc[-1]),
                n_assurance_50=primero(0.5), n_assurance_80=primero(0.8),
                sets_que_no_calzan="/".join(f["conjunto"] for f in filas_sets if not f["calza"]),
                sets_raros_como_nuevos="/".join(f["conjunto"] for f in filas_sets if not f["calza_como_nuevo"]))
    return filas_sets, fila, asg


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
    for i, metodo in enumerate(pod.METODOS):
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
    ax.set_yticks(-np.arange(len(pod.METODOS)), pod.METODOS)
    ax.set_xlim(-2, 102)
    ax.set_xlabel("malas perdidas (%)")
    for c, mk in marcas.items():
        ax.plot([], [], mk, color=pod.TINTA2, mfc="none", label=SETS[c])
    ax.plot([], [], color=pod.AZUL, lw=6, alpha=0.25, label="tipo nuevo: 90 % de la predictiva")
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.45, -0.13), ncol=3)
    ax.set_title("Pérdidas en cada set y lo que se espera de un tipo nuevo", fontsize=10)
    ax = axs[1]
    finales = {}
    for metodo in pod.METODOS:
        a = A[A.metodo == metodo]
        color = pod.NARANJA if metodo.startswith("clasica") else pod.AZUL
        ax.plot(a.n, 100 * a.assurance, color=color, lw=1.4)
        finales[metodo] = 100 * a.assurance.iloc[-1]
    altos = sorted((m for m in finales if finales[m] >= 5), key=finales.get, reverse=True)
    for k, metodo in enumerate(altos):  # etiquetas separadas para que no se encimen
        ax.text(508, finales[altos[0]] + 3 - 4.5 * k, f"{metodo} ({finales[metodo]:.0f} %)", fontsize=7.5,
                color=pod.AZUL, va="center")
    bajos = [m for m in pod.METODOS if m not in altos]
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
    for metodo in pod.METODOS:
        s, m, a = analizar(metodo, d, rng)
        S += s
        M.append(m)
        A += a
    S, M, A = pd.DataFrame(S), pd.DataFrame(M), pd.DataFrame(A)
    S.to_csv(pod.RES / "v7_c2b_sets.csv", index=False, float_format="%.6g")
    M.to_csv(pod.RES / "v7_c2b_metodos.csv", index=False, float_format="%.6g")
    A.to_csv(pod.RES / "v7_c2b_assurance.csv", index=False, float_format="%.6g")
    figura(S, M, A)
    pd.set_option("display.width", 250)
    print(d.pivot_table(index="metodo", columns="conjunto", values="perdidas").to_string())
    print(M.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    print(S[["metodo", "conjunto", "perdidas", "n", "theta_media", "calza", "calza_como_nuevo"]].to_string(index=False))


if __name__ == "__main__":
    main()
