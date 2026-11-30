"""C2a de la v7 (ADR 0023), rehecho en la v8 (ADR 0024, #3): SPRT calibrado para el piloto de un inspector.

Plan: no detección aceptable p0 = 2 % y no aceptable p1 = 5 % (límites «aceptable» y «marginal» del
AIAG), con α = β = 5 %. Las malas se revisan de a una. Cada mala perdida suma log(p1/p0) a la razón de
verosimilitud y cada detectada suma log((1 − p1)/(1 − p0)), que es negativo. Se rechaza el inspector
si la suma llega a `a` y se acepta si baja a `b`. Si a las 386 malas (la prueba fija con los mismos
riesgos, `golillas.estadistica.plan`) no hay decisión, decide la prueba fija: acepta con 12 o menos.

Cambio de la v8 (#3): con los límites de Wald, a = log((1 − β)/α) y b = log(β/(1 − α)), los riesgos
reales son 5,81 % y 6,77 %. Ahora se usan los límites calibrados (`golillas.estadistica.calibrar_sprt`),
que dejan α y β exactos ≤ 5 %. Todo se calcula de forma exacta, por programación dinámica, en vez de
con 100.000 pilotos simulados (las pruebas lo comparan con la simulación). Ojo: este plan demuestra
< 5 %, no < 2 %; el del requisito del 2 % es otro (ADR 0024, sección 3).

1. **El plan:** probabilidad de aceptar y malas promedio según la no detección real, de 0 a 10 % cada
   0,5 %: calibrado (exacto), Wald (exacto) y la aproximación de Wald (1945).
2. **Repetición sobre MANTA:** para cada método y golilla, las malas en orden de nombre de pieza pasan
   una a una (detectada = e13 la retiró). Se informa la decisión con los límites calibrados y con los
   de Wald, y en qué mala.

Salidas: `resultados/v7_c2a_plan.csv`, `resultados/v7_c2a_manta.csv` y `docs/figuras/v7_c2a_sprt.png`.
Segundos en CPU:
    python scripts/v7_c2a_sprt.py
"""

from __future__ import annotations

import importlib.util
from math import log
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import brentq  # noqa: E402

from golillas.estadistica import SPRT, calibrar_sprt  # noqa: E402

RAIZ = Path(__file__).resolve().parents[1]
RES, FIG = RAIZ / "resultados", RAIZ / "docs" / "figuras"


def _modulo(nombre: str):
    spec = importlib.util.spec_from_file_location(nombre, RAIZ / "scripts" / f"{nombre}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


pod = _modulo("v7_c1_pod")  # solo por la paleta y los nombres

P0, P1, ALFA, BETA = 0.02, 0.05, 0.05, 0.05
WALD = SPRT.wald(P0, P1, ALFA, BETA)  # tope en la prueba fija: 386 malas, acepta con 12 perdidas o menos
CAL = calibrar_sprt(P0, P1, ALFA, BETA)  # los mismos tope y pasos, con α y β exactos ≤ 5 %
A, B = CAL.a, CAL.b  # límites de rechazo y de aceptación que se usan
Z_PIERDE, Z_DETECTA = log(P1 / P0), log((1 - P1) / (1 - P0))
N_FIJO, C_FIJO = WALD.n_max, WALD.c_max
ACEPTA_DESDE = int(np.ceil(B / Z_DETECTA - 1e-9))  # malas sin pérdidas para bajar al límite de aceptación
GRILLA = np.round(np.arange(0, 0.1001, 0.005), 3)


def wald(p: float, A: float = WALD.a, B: float = WALD.b) -> tuple[float, float]:  # noqa: N803
    """(probabilidad de aceptar, número promedio de malas) con las aproximaciones de Wald (1945)."""
    ez = p * Z_PIERDE + (1 - p) * Z_DETECTA
    if p == 0:
        return 1.0, B / Z_DETECTA
    if abs(ez) < 1e-12:  # h = 0: el caso límite de Wald
        return A / (A - B), -A * B / (p * Z_PIERDE**2 + (1 - p) * Z_DETECTA**2)

    def g(h: float) -> float:
        return p * (P1 / P0) ** h + (1 - p) * ((1 - P1) / (1 - P0)) ** h - 1

    h = brentq(g, 1e-9, 60) if ez < 0 else brentq(g, -60, -1e-9)
    ea, eb = np.exp(A * h), np.exp(B * h)
    acepta = (ea - 1) / (ea - eb)
    return float(acepta), float((acepta * B + (1 - acepta) * A) / ez)


def repetir(perdida: np.ndarray, A: float = A, B: float = B) -> dict:  # noqa: N803
    """Pasa una secuencia de malas (True = perdida) por el SPRT (por defecto, con los límites calibrados)."""
    llr, d = 0.0, 0
    for n, x in enumerate(perdida, start=1):
        llr += Z_PIERDE if x else Z_DETECTA
        d += int(x)
        if llr >= A:
            return dict(decision="rechaza", en_mala=n, perdidas_al_decidir=d)
        if llr <= B:
            return dict(decision="acepta", en_mala=n, perdidas_al_decidir=d)
    return dict(decision="sin decisión", en_mala=np.nan, perdidas_al_decidir=d)


def limite_rechazo(n: np.ndarray) -> np.ndarray:
    """Perdidas con las que se rechaza a la mala n: d ≥ (A − n Z_DETECTA) / (Z_PIERDE − Z_DETECTA)."""
    return (A - n * Z_DETECTA) / (Z_PIERDE - Z_DETECTA)


def limite_acepta(n: np.ndarray) -> np.ndarray:
    return (B - n * Z_DETECTA) / (Z_PIERDE - Z_DETECTA)


def figura(plan: pd.DataFrame, manta: pd.DataFrame, pun: pd.DataFrame) -> None:
    plt.rcParams.update({
        "figure.facecolor": pod.SUPERFICIE, "axes.facecolor": pod.SUPERFICIE, "savefig.facecolor": pod.SUPERFICIE,
        "axes.edgecolor": pod.EJE, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": pod.GRILLA, "grid.linewidth": 0.6, "axes.axisbelow": True, "font.size": 9,
        "axes.titlelocation": "left", "axes.labelcolor": pod.TINTA2, "xtick.color": pod.TINTA2,
        "ytick.color": pod.TINTA2, "text.color": pod.TINTA, "savefig.dpi": 150, "savefig.bbox": "tight",
    })
    fig, axs = plt.subplots(1, 4, figsize=(18, 5), gridspec_kw=dict(width_ratios=[1, 1, 1.15, 1.2]))
    x = 100 * plan.p
    axs[0].plot(x, plan.acepta, color=pod.AZUL, lw=1.8, label="calibrado (exacto)")
    axs[0].plot(x, plan.acepta_wald_exacto, color=pod.GRIS, lw=1.4, ls="--", label="límites de Wald (exacto)")
    axs[0].set_title("Probabilidad de aceptar el inspector")
    axs[1].plot(x, plan.malas, color=pod.AZUL, lw=1.8, label="calibrado (exacto)")
    axs[1].plot(x, plan.malas_wald_exacto, color=pod.GRIS, lw=1.4, ls="--", label="límites de Wald (exacto)")
    axs[1].axhline(N_FIJO, color=pod.TINTA2, lw=0.8, ls="--")
    axs[1].text(10, N_FIJO, "prueba fija: 386", ha="right", va="bottom", fontsize=8, color=pod.TINTA2)
    axs[1].set_title("Malas que revisa en promedio")
    for ax in axs[:2]:
        for v in (2, 5):
            ax.axvline(v, color=pod.TINTA2, lw=0.7, ls=":")
        ax.set_xlabel("no detección real del inspector (%)")
        ax.legend(frameon=False, fontsize=8)
    n = np.arange(0, 161)
    ax = axs[2]
    ax.fill_between(n, limite_rechazo(n), 10, color=pod.GRILLA, alpha=0.7, lw=0)
    ax.plot(n, limite_rechazo(n), color=pod.TINTA2, lw=1)
    ax.plot(n, np.maximum(limite_acepta(n), -1), color=pod.TINTA2, lw=1, ls="--")
    ax.text(3, 9.5, "zona de rechazo", fontsize=8, color=pod.TINTA2, va="top")
    ax.text(157, 0.25, f"acepta desde la mala {ACEPTA_DESDE},\nsi no perdió ninguna", fontsize=8, color=pod.TINTA2,
            ha="right")
    for conjunto, ls in zip(pod.CONJUNTOS, ("-", "--")):
        for metodo in pod.METODOS:
            s_ = pun[(pun.conjunto == conjunto) & (pun.metodo == metodo) & pun.mala].sort_values("pieza")
            d = np.r_[0, np.cumsum(~s_.retira.to_numpy(bool))]
            r = manta[(manta.conjunto == conjunto) & (manta.metodo == metodo)].iloc[0]
            fin_ = int(r.en_mala) if r.decision != "sin decisión" else len(d) - 1
            color = pod.NARANJA if metodo.startswith("clasica") else pod.AZUL
            ax.step(np.arange(fin_ + 1), d[: fin_ + 1], where="post", color=color, lw=1, ls=ls, alpha=0.85)
            ax.plot(fin_, d[fin_], "o" if r.decision == "rechaza" else "s", color=color, ms=4,
                    mfc=color if r.decision == "rechaza" else "none")
    ax.set_xlim(0, 160)
    ax.set_ylim(0, 10)
    ax.set_xlabel("malas revisadas, en orden de nombre")
    ax.set_ylabel("malas perdidas (acumuladas)")
    ax.set_title("Repetición sobre MANTA (llena: roja; discontinua: amarillo-verde)", fontsize=10)
    ax = axs[3]
    etiquetas, y = [], 0
    for conjunto, corto in zip(pod.CONJUNTOS, ("roja", "a-v")):
        for metodo in pod.METODOS:
            r = manta[(manta.conjunto == conjunto) & (manta.metodo == metodo)].iloc[0]
            color = pod.NARANJA if metodo.startswith("clasica") else pod.AZUL
            if r.decision == "rechaza":
                ax.barh(y, r.en_mala, color=color, height=0.7)
                ax.text(r.en_mala + 1, y, f"rechaza ({int(r.perdidas_al_decidir)} perdidas)", va="center", fontsize=7,
                        color=pod.TINTA2)
            else:
                ax.barh(y, r.malas, color="none", edgecolor=color, height=0.7, hatch="//")
                ax.text(r.malas + 1, y, f"sin decisión ({int(r.perdidas)} perdidas)", va="center", fontsize=7,
                        color=pod.TINTA2)
            etiquetas.append(f"{metodo} · {corto}")
            y -= 1
        y -= 0.6
    ax.set_yticks([0, -1, -2, -3, -4, -5, -6, -7.6, -8.6, -9.6, -10.6, -11.6, -12.6, -13.6], etiquetas, fontsize=8)
    ax.set_xlim(0, 125)
    ax.set_xlabel("mala en la que decide")
    ax.set_title("Dónde decide el SPRT con cada método", fontsize=10)
    fig.suptitle("C2a (rehecho en la v8, #3) · SPRT calibrado: 2 % (acepta) contra 5 % (rechaza), α y β exactos ≤ 5 %. "
                 f"Demuestra < 5 %, no < 2 %. Con MANTA solo se puede rechazar: aceptar pide {ACEPTA_DESDE} malas "
                 "sin pérdidas",
                 x=0.01, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(FIG / "v7_c2a_sprt.png")
    plt.close(fig)


def main() -> None:
    filas = []
    for p in GRILLA:
        p = float(p)
        aw, nw = wald(p)
        a_w, n_w, _ = WALD.exacto(p)
        a_c, n_c, tr = CAL.exacto(p)
        filas.append(dict(p=p, acepta=a_c, malas=n_c, sin_decidir_a_386=tr, acepta_wald_exacto=a_w,
                          malas_wald_exacto=n_w, acepta_wald_aprox=aw, malas_wald_aprox=nw))
    plan = pd.DataFrame(filas)
    plan.to_csv(RES / "v7_c2a_plan.csv", index=False, float_format="%.6g")
    pun = pd.read_csv(RES / "e13_metodos_puntajes.csv")
    manta = []
    for conjunto in pod.CONJUNTOS:
        for metodo in pod.METODOS:
            s = pun[(pun.conjunto == conjunto) & (pun.metodo == metodo) & pun.mala].sort_values("pieza")
            perdida = ~s.retira.to_numpy(bool)
            w = repetir(perdida, WALD.a, WALD.b)
            manta.append(dict(conjunto=conjunto, metodo=metodo, malas=len(s), perdidas=int(perdida.sum()))
                         | repetir(perdida) | {f"{k}_wald": v for k, v in w.items()})
    manta = pd.DataFrame(manta)
    manta.to_csv(RES / "v7_c2a_manta.csv", index=False)
    figura(plan, manta, pun)
    al, be = CAL.riesgos()
    print(f"calibrado: rechaza con LLR ≥ {A:.4f}, acepta con LLR ≤ {B:.4f}; α = {al:.4f}, β = {be:.4f}; "
          f"prueba fija {N_FIJO} malas, c = {C_FIJO}; acepta desde la mala {ACEPTA_DESDE} sin pérdidas")
    print(f"rechazo: d ≥ {A / (Z_PIERDE - Z_DETECTA):.3f} + {-Z_DETECTA / (Z_PIERDE - Z_DETECTA):.4f} n")
    pd.set_option("display.width", 200)
    print(plan.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    print(manta.to_string(index=False))


if __name__ == "__main__":
    main()
