"""Métricas que no dependen del umbral (#32): el AUC y su intervalo por bootstrap.

Antes vivían en experimentos/e09_ajuste_redes.py, y para calcular un AUC había que cargar torch y la
cadena de experimentos. Las mismas funciones, sin cambios: e09 a e13 las importan desde aquí.
"""

from __future__ import annotations

import numpy as np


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
