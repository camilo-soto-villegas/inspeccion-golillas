"""Forma global de la silueta (#14, ADR 0027): un detector genérico de piezas con la forma rota.

Mismo contrato que los demás métodos del ADR 0017:

    m = Forma().ajustar(piezas_buenas)
    S = m.puntajes_vistas(piezas)     # piezas × vistas; ∞ si la pieza no se midió en esa vista

Sirve para golillas y para una tableta sin agujero: no supone ningún agujero ni ningún radio.

Por vista:
1. Gris y suavizado gaussiano (σ = 1). Otsu separa dos poblaciones; el **fondo** es la que domina el borde
   de la imagen (mediana del marco de 3 px), así que la polaridad sale sola (pieza oscura sobre papel claro
   o al revés). La pieza es la componente más grande que no toca el borde; si no hay, la vista no se mide.
2. Silueta = contorno exterior relleno (el agujero no cuenta: la tableta no tiene).
3. Descriptores invariantes a la posición (y a la rotación): log del área, log del perímetro, circularidad
   4πA/P², solidez (área / casco convexo), extensión (área / rectángulo mínimo girado), log de los ejes mayor y
   menor y excentricidad de la elipse equivalente (de los momentos centrales), y los 7 momentos de Hu en
   −sign(h)·log10|h| (con piso 1e-15). 15 números.
4. Un modelo por posición de vista (cada una de las 5 vistas de MANTA tiene otro ángulo de cámara): escalado
   robusto (mediana y rango intercuartil) y covarianza de Ledoit-Wolf. Puntaje = distancia de Mahalanobis.

Solo se aprende de buenas. La pieza toma el máximo de sus vistas (lo hace quien llama, como en los demás).
"""

from __future__ import annotations

import cv2
import numpy as np
from sklearn.covariance import LedoitWolf

SIGMA = 1.0  # σ del suavizado antes de Otsu (px): quita el grano JPEG sin mover el borde
MARCO = 3  # px del marco de la imagen que decide cuál es el fondo
AREA_MIN = 100  # px²: una componente más chica es ruido, no una pieza
PISO_HU = 1e-15  # por debajo, un Hu es ruido de redondeo de doble precisión
PISO_IQR = 1e-3  # piso del rango intercuartil: un descriptor casi constante no puede dominar la distancia
MIN_AJUSTE = 10  # buenas medidas mínimas para ajustar una vista; con menos la vista no se puntúa (∞)
NOMBRES = ("log_area", "log_perimetro", "circularidad", "solidez", "extension", "log_eje_mayor", "log_eje_menor",
           "excentricidad", *(f"hu{i}" for i in range(1, 8)))


def silueta(img: np.ndarray) -> np.ndarray | None:
    """Máscara 0/1 uint8 de la silueta rellena, o None si no hay una pieza completa en la vista."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    if g.dtype != np.uint8 or g.ndim != 2 or min(g.shape) < 2 * MARCO + 8:
        return None
    g = cv2.GaussianBlur(g, (0, 0), SIGMA)
    t, alto = cv2.threshold(g, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    marco = np.concatenate([alto[:MARCO].ravel(), alto[-MARCO:].ravel(), alto[:, :MARCO].ravel(),
                            alto[:, -MARCO:].ravel()])
    fg = (1 - alto) if marco.mean() > 0.5 else alto  # el fondo es lo que domina el borde
    n, lab, st, _ = cv2.connectedComponentsWithStats(fg.astype(np.uint8), connectivity=8)
    h, w = g.shape
    mejor, area = 0, 0
    for j in range(1, n):
        x, y, ww, hh, a = st[j]
        if x == 0 or y == 0 or x + ww >= w or y + hh >= h:
            continue  # toca el borde: está cortada o es sombra del encuadre
        if a > area:
            mejor, area = j, int(a)
    if area < AREA_MIN:
        return None
    cnts, _ = cv2.findContours((lab == mejor).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    m = np.zeros(g.shape, np.uint8)
    cv2.drawContours(m, [max(cnts, key=cv2.contourArea)], -1, 1, -1)
    return m


def descriptores(m: np.ndarray) -> np.ndarray:
    """Los 15 descriptores de `NOMBRES` de una silueta 0/1."""
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cnts, key=cv2.contourArea)
    mo = cv2.moments(m, binaryImage=True)
    area = mo["m00"]
    per = cv2.arcLength(c, True)
    a_c = max(cv2.contourArea(c), 1e-9)  # área del contorno de centros de píxel: con ella, solidez y extensión ≤ 1
    casco = max(cv2.contourArea(cv2.convexHull(c)), a_c)
    (_, (rw, rh), _) = cv2.minAreaRect(c)
    # elipse equivalente: autovalores de la covarianza de la silueta (ejes = 4·√λ)
    a, b, d = mo["mu20"] / area, mo["mu02"] / area, mo["mu11"] / area
    tr, disc = a + b, np.sqrt(((a - b) / 2) ** 2 + d**2)
    l1, l2 = max(tr / 2 + disc, 1e-9), max(tr / 2 - disc, 1e-9)
    mayor, menor = 4 * np.sqrt(l1), 4 * np.sqrt(l2)
    hu = cv2.HuMoments(mo).ravel()
    hu = -np.sign(hu) * np.log10(np.maximum(np.abs(hu), PISO_HU))
    return np.array([np.log(area), np.log(max(per, 1e-9)), 4 * np.pi * a_c / max(per, 1e-9) ** 2,
                     a_c / casco, min(a_c / max(rw * rh, 1e-9), 1.0), np.log(mayor), np.log(menor),
                     np.sqrt(1 - l2 / l1), *hu])


def rasgos_vista(img: np.ndarray) -> np.ndarray | None:
    """Descriptores de una vista, o None si no se mide (no hay pieza completa o el cálculo falla)."""
    try:
        m = silueta(img)
        if m is None:
            return None
        x = descriptores(m)
        return x if np.isfinite(x).all() else None
    except Exception:  # noqa: BLE001 — sin medir = ∞, como los demás métodos
        return None


class Forma:
    """Mahalanobis de los descriptores de la silueta, un modelo por posición de vista."""

    def __init__(self, perfil: dict | None = None, vistas: tuple | None = None):
        self.perfil, self.vistas_pedidas = perfil, vistas
        self.mod: dict[int, tuple] = {}  # vista -> (mediana, iqr, LedoitWolf)
        self.sin_medir = 0
        self.info = {"descriptores": len(NOMBRES)}

    def _vistas(self, piezas) -> list[int]:
        n = len(piezas[0].vistas)
        return list(range(n)) if self.vistas_pedidas is None else list(self.vistas_pedidas)

    def ajustar(self, piezas):
        self.indices = self._vistas(piezas)
        self.sin_medir, usadas = 0, []
        for k in self.indices:
            X = [rasgos_vista(p.vistas[k]) for p in piezas]
            ok = np.array([x is not None for x in X])
            self.sin_medir += int((~ok).sum())
            if ok.sum() < MIN_AJUSTE:
                continue  # esta vista no se puede aprender: puntuará ∞
            X = np.array([x for x in X if x is not None])
            med = np.median(X, 0)
            iqr = np.maximum(np.subtract(*np.percentile(X, [75, 25], axis=0)), PISO_IQR)
            self.mod[k] = (med, iqr, LedoitWolf().fit((X - med) / iqr))
            usadas.append(k)
        if not usadas:
            raise ValueError(f"ninguna vista tiene {MIN_AJUSTE} buenas medidas")
        self.info["vistas_usadas"] = usadas
        return self

    def _puntaje(self, img: np.ndarray, k: int) -> float:
        if k not in self.mod:
            return float("inf")
        x = rasgos_vista(img)
        if x is None:
            return float("inf")
        med, iqr, lw = self.mod[k]
        return float(np.sqrt(max(lw.mahalanobis(((x - med) / iqr)[None, :])[0], 0.0)))

    def puntajes_vistas(self, piezas) -> np.ndarray:
        S = np.full((len(piezas), len(self.indices)), np.inf)
        for i, p in enumerate(piezas):
            for j, k in enumerate(self.indices):
                S[i, j] = self._puntaje(p.vistas[k], k)
        return S

    def una_pieza(self, pieza) -> float:
        """Lo que hace la línea con una pieza (para medir la latencia)."""
        return float(self.puntajes_vistas([pieza])[0].max())
