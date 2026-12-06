"""Fuga de datos (P2, #32): hash perceptual y vecina más cercana entre piezas de prueba y de entrenamiento.

Hash perceptual propio (pHash por DCT, Zauner 2010): cada vista se pasa a gris, se lleva a 32 × 32 px,
se toma la DCT 2D y se quedan los 8 × 8 coeficientes de más baja frecuencia sin el de continua; cada bit
dice si el coeficiente supera la mediana. Son 63 bits por vista. La distancia entre dos piezas es la media
de las distancias de Hamming de sus vistas. `scripts/fuga.py` lo aplica a MANTA.
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy.stats import binomtest

PERCENTIL = 1.0  # % de la referencia «piezas distintas» que queda bajo el umbral


def phash(vista: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(vista, cv2.COLOR_BGR2GRAY) if vista.ndim == 3 else vista
    d = cv2.dct(cv2.resize(g, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32))[:8, :8].ravel()[1:]
    return d > np.median(d)


def vecina(A: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Distancia media de Hamming (por vista) de cada pieza de A a su vecina más cercana en B."""
    D = np.zeros((len(A), len(B)))
    for v in range(A.shape[1]):
        D += (A[:, v, None, :] != B[None, :, v, :]).sum(-1)
    D /= A.shape[1]
    j = D.argmin(1)
    return D[np.arange(len(A)), j], j


def resumir(ref: np.ndarray, dp: np.ndarray, percentil: float = PERCENTIL) -> dict:
    """Umbral de «misma pieza» y cuántas de prueba quedan bajo él, con la binomial exacta contra el percentil.

    `ref`: distancias de las que calibran a su vecina entre las que ajustan (piezas distintas del mismo
    montaje); `dp`: las de prueba a su vecina entre las que ajustan. Sin fuga, cerca del `percentil` % de
    las de prueba queda bajo el umbral por azar.
    """
    umbral = float(np.percentile(ref, percentil))
    bajo = int((dp <= umbral).sum())
    return dict(umbral_bits=umbral, ref_mediana=float(np.median(ref)), ref_min=float(ref.min()),
                prueba_mediana=float(np.median(dp)), prueba_min=float(dp.min()),
                prueba_bajo_umbral=bajo, n_prueba=len(dp),
                p_binomial=float(binomtest(bajo, len(dp), percentil / 100, alternative="greater").pvalue))
