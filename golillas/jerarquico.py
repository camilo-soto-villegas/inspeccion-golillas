"""Modelo jerárquico beta-binomial con «assurance» (ADR 0023, BDA3 5.3; #32).

Las malas perdidas de cada set siguen una binomial con su propia tasa θ_j, y las tasas salen de una misma
Beta(α, β). El prior es p(α, β) ∝ (α + β)^(−5/2) (BDA3, ecuación 5.9) y la posterior de (α, β) se calcula
en una grilla sobre (log(α/β), log(α + β)) con el jacobiano de la ecuación 5.10, sin MCMC.

- `Grilla`: la posterior, para sacar (α, β) y para P(θ < 2 % | sets, piloto).
- `analizar`: chequeo predictivo por set, el tipo nuevo y la assurance de un método.
- `perdidas`: las malas perdidas de cada set y método, desde los CSV de e13.

Exploratorio, fuera del pre-registro (ADR 0024, sección 3). Antes vivía en `scripts/v7_c2b_jerarquico.py`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import betainc, betaln, expit

from .pod import METODOS, RES

SETS = {"manta_red_washer": "MANTA roja", "manta_yellow_green_washer": "MANTA amarillo-verde",
        "roboflow_saksit_metal_washer": "saksit", "edge_impulse": "Edge Impulse",
        "roboflow_washer_classifier": "Washer Classifier"}
U_RANGO, V_RANGO, PUNTOS = (-8.0, 4.0), (-3.0, 10.0), 500  # log(α/β), log(α+β)
BORDE, MASA_BORDE = 0.05, 0.01
META, CONFIANZA = 0.02, 0.95
REPLICAS = SIMULACIONES = 4000
N_PILOTO = np.arange(10, 501, 10)


def perdidas(res=RES) -> pd.DataFrame:
    pun = pd.read_csv(res / "e13_metodos_puntajes.csv")
    m = pun[pun.mala].groupby(["conjunto", "metodo"]).agg(n=("retira", "size"), detectadas=("retira", "sum"))
    m = m.reset_index()
    inf = pd.read_csv(res / "e13_informa.csv")
    inf = inf[inf.conjunto.isin(SETS) & inf.aplica.astype(bool) & inf.n_malas.notna()]
    inf = inf.rename(columns={"n_malas": "n", "malas": "detectadas"})[["conjunto", "metodo", "n", "detectadas"]]
    d = pd.concat([m, inf], ignore_index=True)
    d = d[d.metodo.isin(METODOS)].astype({"n": int, "detectadas": int})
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
