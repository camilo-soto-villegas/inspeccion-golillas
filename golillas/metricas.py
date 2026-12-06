"""Métricas de un método de detección (#32): el AUC y su intervalo por bootstrap, el punto ROC y McNemar.

Antes vivían en experimentos/e09_ajuste_redes.py, y para calcular un AUC había que cargar torch y la
cadena de experimentos. Las mismas funciones, sin cambios: e09 a e13 las importan desde aquí.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.stats import binomtest

FALSAS_MAX = 0.05  # criterio AIAG «aceptable» de falsas (ADR 0017)
P_MCNEMAR = 0.05  # dos colas, la misma confianza (95 %) de los IC del ADR 0017


def auc(y, s) -> float:
    """Área bajo la curva ROC = probabilidad de que una mala puntúe más alto que una buena (empates: ½)."""
    y, s = np.asarray(y, bool), np.asarray(s, float)
    a, b = s[y][:, None], s[~y][None, :]
    return float((a > b).mean() + 0.5 * (a == b).mean())


def auc_ic(y, s, n=2000):
    """IC95 del AUC por bootstrap estratificado (se remuestrean malas y buenas por separado), semilla 0."""
    y, s = np.asarray(y, bool), np.asarray(s, float)
    rng = np.random.default_rng(0)
    im, ib = np.where(y)[0], np.where(~y)[0]
    yy = np.r_[np.ones(len(im), bool), np.zeros(len(ib), bool)]
    v = [auc(yy, np.r_[s[rng.choice(im, len(im))], s[rng.choice(ib, len(ib))]]) for _ in range(n)]
    return np.percentile(v, [2.5, 97.5])


def punto_roc(s: np.ndarray, mala: np.ndarray, falsas_max: float = FALSAS_MAX) -> tuple[float, int, int]:
    """(umbral, malas detectadas, buenas retiradas) con el umbral más permisivo de ≤ floor(5 % · buenas) falsas.

    Un puntaje infinito (la clásica no logró medir la pieza) se retira siempre.
    """
    b = np.sort(s[~mala])[::-1]
    k = math.floor(falsas_max * len(b))
    n_inf = int(np.isinf(b).sum())
    if n_inf > k:
        return math.inf, int(np.isinf(s[mala]).sum()), n_inf
    u = b[k] if k < len(b) else -math.inf
    return float(u), int((s[mala] > u).sum()), int((b > u).sum())


def mcnemar(a_bien: np.ndarray, b_bien: np.ndarray) -> int:
    """+1 si A acierta significativamente más piezas que B, −1 si menos, 0 si no se distinguen."""
    n10, n01 = int((a_bien & ~b_bien).sum()), int((~a_bien & b_bien).sum())
    if n10 + n01 == 0 or binomtest(n10, n10 + n01).pvalue >= P_MCNEMAR:
        return 0
    return 1 if n10 > n01 else -1
