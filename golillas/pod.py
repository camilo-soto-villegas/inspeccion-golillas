"""Curva POD «hit/miss» del MIL-HDBK-1823A (ADR 0023, #32): ajuste logit, cota a90/95 y diagnósticos.

Antes vivía en `scripts/v7_c1_pod.py`, y tres scripts más lo cargaban con `importlib`. Aquí queda solo la
estadística, sin figuras ni escritura de archivos; los scripts son CLI delgadas que la importan.

- `ajustar`: máxima verosimilitud por Newton con medio paso; informa si convergió (#19).
- `perfil` y `cota_superior`: la cota a_p/95 por perfil de verosimilitud (χ²₁(0,90) = 2,706, que es la
  cota unilateral del 95 % de una cantidad; el contorno conjunto χ²₂(0,95) va como sensibilidad).
- `curva_pod`: un ajuste completo (pendiente, mezcla de tipos de defecto, a50, a90, a90/95, lectura).
- `banda`: la curva y su cota inferior, para la figura.
- `datos`: las malas de e13 con su área, validada (un área ≤ 0 o no finita es un error, #19).

Exploratorio: la POD queda como lectura, no como requisito (ADR 0024, sección 3).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize_scalar
from scipy.special import expit, logit
from scipy.stats import chi2

from .datos import RAIZ

RES = RAIZ / "resultados"

CONJUNTOS = {"manta_red_washer": "MANTA roja", "manta_yellow_green_washer": "MANTA amarillo-verde"}
METODOS = ["clasica_4", "clasica_v3_6", "patchcore_propio", "patchcore", "padim", "dinomaly", "winclip"]
GRUPOS = ("fragmentation", "stain", "scratch", "multi_anomalies")  # el resto va a «otros»
C_UNO = chi2.ppf(0.90, 1)  # 2,706: cota unilateral del 95 % para a90 (perfil de verosimilitud)
C_DOS = chi2.ppf(0.95, 2)  # 5,991: contorno conjunto del 95 % de (b0, b1), solo sensibilidad
ALFA_PRUEBA = 0.05
TOPE_LOG = np.log(1e8)  # px: muy por encima de una vista entera (65.536 px); si no cierra antes, es infinito
VISTA_PX = 256 * 256


# ---------------------------------------------------------------- verosimilitud logística
def loglik(eta: np.ndarray, y: np.ndarray) -> float:
    return float(np.sum(y * eta - np.logaddexp(0.0, eta)))


def ajustar_informe(X: np.ndarray, y: np.ndarray, iters: int = 500) -> tuple[np.ndarray, float, bool, int]:
    """Máxima verosimilitud por Newton con medio paso: (coeficientes, log-verosimilitud, convergió, iteraciones).

    Convergió = el último paso cambió la log-verosimilitud en menos de 1e-11 antes de agotar `iters`. Con
    separación completa la verosimilitud sube hacia un supremo finito: Newton se detiene ahí (`curva_pod` ya
    descarta ese caso con `separa`). Si se agotan las iteraciones, `convergio` es False (#19).
    """
    b = np.zeros(X.shape[1])
    l_ant = loglik(X @ b, y)
    for it in range(iters):
        p = expit(X @ b)
        g = X.T @ (y - p)
        H = X.T @ (X * (p * (1 - p))[:, None])
        paso = np.linalg.lstsq(H + 1e-10 * np.eye(len(b)), g, rcond=None)[0]
        t = 1.0
        while True:
            bn = b + t * paso
            ln = loglik(X @ bn, y)
            if ln >= l_ant - 1e-12 or t < 1e-10:
                break
            t /= 2
        b, cambio, l_ant = bn, ln - l_ant, ln
        if abs(cambio) < 1e-11:
            return b, l_ant, True, it + 1
    return b, l_ant, False, iters


def ajustar(X: np.ndarray, y: np.ndarray, iters: int = 500) -> tuple[np.ndarray, float]:
    """Como `ajustar_informe`, sin el estado de convergencia: si hay separación, llega al supremo (finito)."""
    b, l_max, _, _ = ajustar_informe(X, y, iters)
    return b, l_max


def separa(x: np.ndarray, y: np.ndarray) -> bool:
    """El tamaño separa por completo (o casi) las detectadas de las perdidas."""
    si, no = x[y == 1], x[y == 0]
    return bool(si.min() >= no.max() or si.max() <= no.min())


def perfil(x: np.ndarray, y: np.ndarray, p: float, L: float) -> float:
    """Máxima log-verosimilitud con log(a_p) = L fijo: η = logit(p) + b1 (x − L), con b1 > 0."""
    lp = logit(p)
    r = minimize_scalar(lambda t: -loglik(lp + np.exp(t) * (x - L), y), bounds=(-15.0, 8.0), method="bounded",
                        options={"xatol": 1e-10})
    return -float(r.fun)


def cota_superior(x: np.ndarray, y: np.ndarray, p: float, l_max: float, L_hat: float, c: float) -> float:
    """Mayor log(a_p) con 2 (ℓ̂ − ℓ_perfil) ≤ c; infinito si no cierra bajo TOPE_LOG."""
    def g(L: float) -> float:
        return 2 * (l_max - perfil(x, y, p, L)) - c

    a, paso = L_hat, 0.02
    while a < TOPE_LOG:
        b = min(a + paso, TOPE_LOG)
        if g(b) > 0:
            return brentq(g, a, b, xtol=1e-8)
        a, paso = b, paso * 1.25
    return np.inf


# ---------------------------------------------------------------- un ajuste
def validar_areas(area) -> np.ndarray:
    """Las áreas como arreglo; un área ≤ 0 o no finita es un error (log(0) = −∞ invalida la regresión, #19)."""
    area = np.asarray(area, float)
    if not np.isfinite(area).all() or (area <= 0).any():
        raise ValueError(f"hay {int((~np.isfinite(area) | (area <= 0)).sum())} áreas ≤ 0 o no finitas: "
                         "sin tamaño no se puede ajustar la POD (excluir esas piezas e informarlas)")
    return area


def curva_pod(x: np.ndarray, y: np.ndarray, area: np.ndarray, grupo: np.ndarray) -> dict:
    area = validar_areas(area)
    n, d = len(y), int(y.sum())
    fila = dict(n=n, detectadas=d, area_min=float(area.min()), area_max=float(area.max()))
    if d in (0, n):
        return fila | dict(estado="todas" if d == n else "ninguna", lectura="sin ajuste posible: " +
                           ("detecta todas" if d == n else "no detecta ninguna"))
    if separa(x, y):
        return fila | dict(estado="separacion", lectura="sin ajuste posible: el tamaño separa por completo")
    uno = np.ones(n)
    l0 = loglik(np.full(n, logit(d / n)), y)
    (b0, b1), l1, convergio, _ = ajustar_informe(np.c_[uno, x], y)
    if not convergio:  # un ajuste que no convergió no pasa a la cota ni a la lectura (#19)
        return fila | dict(estado="sin_convergencia", lectura="sin ajuste: Newton no convergió en 500 iteraciones")
    D = 2 * (l1 - l0)
    p_pend = float(chi2.sf(D, 1))
    _, l_lin = ajustar(np.c_[uno, area / 1000.0], y)  # área en miles de px, solo para la deviance
    # mezcla de tipos de defecto: el grupo como factor (el primero presente queda de referencia)
    presentes = [g for g in (*GRUPOS, "otros") if (grupo == g).any()]
    Xg = np.c_[uno, x, *[(grupo == g).astype(float) for g in presentes[1:]]]
    _, l_g = ajustar(Xg, y)
    sep_g = [g for g in presentes if y[grupo == g].min() == y[grupo == g].max()]
    D_g = 2 * (l_g - l1)
    p_mezcla = float(chi2.sf(D_g, len(presentes) - 1))
    fila |= dict(b0=b0, b1=b1, D_pendiente=D, p_pendiente=p_pend, dev_log=-2 * l1, dev_lineal=-2 * l_lin,
                 delta_dev_lineal_menos_log=2 * (l1 - l_lin), D_mezcla=D_g, gl_mezcla=len(presentes) - 1,
                 p_mezcla=p_mezcla, grupos_separados="/".join(sep_g))
    hay_curva = b1 > 0 and p_pend < ALFA_PRUEBA
    if b1 > 0:
        fila |= dict(a50=float(np.exp(-b0 / b1)), a90=float(np.exp((logit(0.9) - b0) / b1)))
        L90 = (logit(0.9) - b0) / b1
        fila |= dict(a90_95=float(np.exp(cota_superior(x, y, 0.9, l1, L90, C_UNO))),
                     a90_95_conjunto=float(np.exp(cota_superior(x, y, 0.9, l1, L90, C_DOS))))
    if not hay_curva:
        fila |= dict(estado="sin_relacion", lectura="sin curva POD: la pendiente no es positiva con p < 0,05 "
                     + f"(b1 = {b1:.2f}, p = {p_pend:.3f})".replace(".", ","))
        return fila
    a95 = fila["a90_95"]
    asegura = float((area >= a95).mean()) if np.isfinite(a95) else 0.0
    fila |= dict(estado="curva", frac_aseguradas=asegura)
    if not np.isfinite(a95):
        lectura = "no alcanza el 90 % en el rango medido (la cota no cierra)"
    elif a95 > area.max():
        lectura = "no alcanza el 90 % en el rango medido"
    else:
        lectura = f"a90/95 = {miles(a95)} px; el {asegura:.0%} de las malas tiene un defecto de ese tamaño o más"
        lectura = lectura.replace("%", " %")
    if p_mezcla < ALFA_PRUEBA:
        p_txt = "p < 0,0001" if p_mezcla < 1e-4 else f"p = {p_mezcla:.4f}".replace(".", ",")
        lectura += f" · mezcla de tipos de defecto ({p_txt})"
    return fila | dict(lectura=lectura)


def banda(x: np.ndarray, y: np.ndarray, b0: float, b1: float, l1: float) -> pd.DataFrame:
    """La curva ajustada y su cota inferior del 95 % (a_p/95 para p de 0,05 a 0,95), para la figura."""
    filas = []
    for p in np.round(np.arange(0.05, 0.951, 0.05), 2):
        Lp = (logit(p) - b0) / b1
        filas.append(dict(p=p, a_p=float(np.exp(Lp)), a_p_95=float(np.exp(cota_superior(x, y, p, l1, Lp, C_UNO)))))
    return pd.DataFrame(filas)


# ---------------------------------------------------------------- todo
def datos(res=RES) -> pd.DataFrame:
    areas = pd.read_csv(res / "v7_c1_areas.csv")
    pun = pd.read_csv(res / "e13_metodos_puntajes.csv")
    pun = pun[pun.mala & pun.metodo.isin(METODOS)][["conjunto", "metodo", "pieza", "defecto", "retira"]]
    d = pun.merge(areas.drop(columns="defecto"), on=["conjunto", "pieza"], how="left", validate="many_to_one")
    if d.a_max.isna().any() or len(d) != len(METODOS) * len(areas):
        raise ValueError("las malas de e13 y la tabla de áreas no calzan")
    validar_areas(d[["a_max", "a_total"]].to_numpy())
    d["grupo"] = np.where(d.defecto.isin(GRUPOS), d.defecto, "otros")
    return d


def miles(v: float) -> str:
    return f"{v:,.0f}".replace(",", ".")
