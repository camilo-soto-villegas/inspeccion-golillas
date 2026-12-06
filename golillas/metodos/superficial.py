"""Visión clásica superficial (#9): rayas, manchas y poros sobre el anillo, sin entrenamiento de redes.

La clásica geométrica (`clasica.py`) mide la forma y casi no ve la superficie. Este método hace lo
contrario y usa la misma interfaz que los demás del ADR 0017:

    m = Superficial(perfil).ajustar(piezas_buenas)
    S = m.puntajes_vistas(piezas)     # piezas × vistas (una sola, la de arriba, salvo `todas_las_vistas`)

Cadena por vista, con la polaridad y la escala del perfil del tipo:
1. Segmenta como la geométrica (preproceso y segmentación de calibracion.json) y saca del relleno y del
   agujero dos círculos: centro y radio.
2. **Desenrolla** el anillo en una banda polar de NR × NA muestras: el eje radial va de 0 a 1 entre el
   círculo interior y el exterior (así sirve la excentricidad y no importa el tamaño) y se recortan los
   bordes, que son asunto de la geométrica. Una raya, una mancha o un poro quedan como un detalle de la banda.
3. Quita la luz: resta un pasabajos de la banda (la luz cambia suave con el ángulo, el defecto no).
4. Respuestas locales: top-hat y black-hat de dos tamaños (manchas, poros, picaduras; multiescala), un
   banco de Gabor de 4 orientaciones (rayas y textura orientada) y el desvío del detalle respecto de la
   referencia.
5. **Referencia de las buenas:** por cada respuesta y cada fila radial, la media y la desviación sobre
   todos los ángulos de todas las buenas que ajustan. La banda no se alinea en ángulo (la pieza gira
   libre), así que la referencia es por radio, no por píxel.
6. Puntaje de una respuesta = máximo del z suavizado; se estandariza con la distribución de ese máximo
   en las buenas y el puntaje de la pieza es el mayor de las respuestas. Más alto = más raro.

Una pieza que no se logra medir (no segmenta o no tiene agujero) recibe ∞, como en la geométrica.
"""

from __future__ import annotations

import cv2
import numpy as np

from golillas import preproceso, segmentacion
from golillas.metodos.clasica import D, montar

NR, NA = 24, 360  # muestras radiales y angulares de la banda
RHO = (0.15, 0.85)  # tramo del anillo que se mira (0 = borde interior, 1 = exterior)
LUZ = 24  # σ (muestras de ángulo) del pasabajos que se resta como luz
CANALES = ("ref", "bh5", "th5", "bh13", "th13", "gab0", "gab45", "gab90", "gab135")
SUAVE = 1.0  # σ del suavizado del z antes de tomar el máximo
PISO_SD = 0.05  # mínimo de la desviación de un máximo entre buenas (evita dividir por casi 0)


def _gabor(theta: float) -> np.ndarray:
    k = cv2.getGaborKernel((15, 15), 2.5, theta, 6.0, 0.6, 0.0, ktype=cv2.CV_32F)
    return k - k.mean()  # sin componente continua: no responde al brillo parejo


GABOR = [_gabor(t) for t in np.deg2rad([0, 45, 90, 135])]
ELIPSE = {n: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n)) for n in (5, 13)}


def circulos(g: np.ndarray) -> tuple | None:
    """((cx, cy, R), (cx, cy, r)) del anillo a partir de la segmentación, o None si no se puede medir."""
    m = segmentacion.segmentar(g, D["segmentacion"])
    relleno, agujero = segmentacion.partes(m)
    if relleno.sum() < 400 or agujero.sum() < 20:
        return None
    mo, mi = cv2.moments(relleno, binaryImage=True), cv2.moments(agujero, binaryImage=True)
    ext = (mo["m10"] / mo["m00"], mo["m01"] / mo["m00"], float(np.sqrt(mo["m00"] / np.pi)))
    inte = (mi["m10"] / mi["m00"], mi["m01"] / mi["m00"], float(np.sqrt(mi["m00"] / np.pi)))
    return (ext, inte) if inte[2] < ext[2] - 6 else None


def banda_polar(gris: np.ndarray, ext, inte, rho=RHO, nr=NR, na=NA) -> np.ndarray:
    """Desenrolla el anillo entre el círculo interior y el exterior en una banda nr × na (float32)."""
    th = np.linspace(0, 2 * np.pi, na, endpoint=False, dtype=np.float32)
    p = np.linspace(rho[0], rho[1], nr, dtype=np.float32)[:, None]
    cx = (1 - p) * inte[0] + p * ext[0]
    cy = (1 - p) * inte[1] + p * ext[1]
    r = (1 - p) * inte[2] + p * ext[2]
    mx = (cx + r * np.cos(th)[None, :]).astype(np.float32)
    my = (cy + r * np.sin(th)[None, :]).astype(np.float32)
    return cv2.remap(gris.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _envolver(b: np.ndarray, pad: int) -> np.ndarray:
    """Cierra la banda sobre sí misma en el ángulo (el ángulo 0 y el 360 son el mismo punto)."""
    return np.pad(b, ((0, 0), (pad, pad)), mode="wrap")


def respuestas(b: np.ndarray) -> np.ndarray:
    """Pila de respuestas locales (len(CANALES) × nr × na) de una banda polar."""
    pad = 3 * LUZ
    luz = cv2.GaussianBlur(_envolver(b, pad), (0, 0), sigmaX=LUZ, sigmaY=4, borderType=cv2.BORDER_REPLICATE)
    d = _envolver(b, pad) - luz  # detalle sin la luz
    out = [d]
    for n in (5, 13):
        out += [cv2.morphologyEx(d, cv2.MORPH_BLACKHAT, ELIPSE[n], borderType=cv2.BORDER_REPLICATE),
                cv2.morphologyEx(d, cv2.MORPH_TOPHAT, ELIPSE[n], borderType=cv2.BORDER_REPLICATE)]
    out += [np.abs(cv2.filter2D(d, cv2.CV_32F, k, borderType=cv2.BORDER_REPLICATE)) for k in GABOR]
    r = np.stack(out)[:, :, pad:-pad]
    r[0] = np.abs(r[0])
    return r


class Superficial:
    """Rayas, manchas y poros con la banda polar del anillo; solo se aprende de buenas."""

    def __init__(self, perfil: dict, todas_las_vistas: bool = False):
        self.perfil, self.todas = perfil, todas_las_vistas
        p = perfil
        if todas_las_vistas:
            self.vistas = [(v["vista"], v["invertir"], v["escala"]) for v in p["por_vista"]]
        else:
            self.vistas = [(p["vista_arriba"], p["invertir"], p["escala"])]
        self.mod = {}  # vista -> (mu, sd, media_max, sd_max), cada uno por canal
        self.sin_medir = 0
        self.info = {"nr": NR, "na": NA, "canales": len(CANALES)}

    def banda(self, img: np.ndarray, invertir: bool, escala: float) -> np.ndarray | None:
        """Banda polar de una vista, o None si no se mide."""
        try:
            v = montar(img, invertir, escala)
            c = circulos(preproceso.preprocesar(v, D["preproceso"]))
            return None if c is None else banda_polar(preproceso.gris(v), *c)
        except Exception:  # noqa: BLE001 — sin medir = ∞, como la geométrica
            return None

    @staticmethod
    def _maximos(R: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
        """Máximo del z suavizado de cada respuesta (len(CANALES),)."""
        z = (R - mu[:, :, None]) / sd[:, :, None]
        return np.array([cv2.GaussianBlur(zc, (0, 0), SUAVE).max() for zc in z])

    def _ajustar_vista(self, bandas: list[np.ndarray]):
        R = [respuestas(b) for b in bandas]
        n = len(R)
        mu = sum(r.mean(2) for r in R) / n  # canal × fila
        sd = np.sqrt(sum(((r - mu[:, :, None]) ** 2).mean(2) for r in R) / n)
        sd = np.maximum(sd, 1e-3)
        M = np.array([self._maximos(r, mu, sd) for r in R])
        return mu, sd, M.mean(0), np.maximum(M.std(0), PISO_SD)

    def ajustar(self, piezas):
        n_sin = 0
        for k, inv, esc in self.vistas:
            B = [self.banda(p.vistas[k], inv, esc) for p in piezas]
            ok = [b for b in B if b is not None]
            n_sin += len(B) - len(ok)
            if len(ok) < 2:
                raise ValueError(f"vista {k}: se miden menos de 2 buenas de {len(B)}")
            self.mod[k] = self._ajustar_vista(ok)
        self.sin_medir = n_sin
        return self

    def _puntaje(self, b: np.ndarray, k: int) -> float:
        mu, sd, mm, sm = self.mod[k]
        return float(((self._maximos(respuestas(b), mu, sd) - mm) / sm).max())

    def puntajes_vistas(self, piezas) -> np.ndarray:
        S = np.full((len(piezas), len(self.vistas)), np.inf)
        for i, p in enumerate(piezas):
            for j, (k, inv, esc) in enumerate(self.vistas):
                b = self.banda(p.vistas[k], inv, esc)
                if b is not None:
                    S[i, j] = self._puntaje(b, k)
        return S

    def mapa(self, img: np.ndarray, k: int | None = None) -> np.ndarray | None:
        """z máximo por píxel de la banda de una vista (para mirar dónde ve el defecto); None si no mide."""
        k = self.vistas[0][0] if k is None else k
        _, inv, esc = next(v for v in self.vistas if v[0] == k)
        b = self.banda(img, inv, esc)
        if b is None:
            return None
        mu, sd, _, _ = self.mod[k]
        z = (respuestas(b) - mu[:, :, None]) / sd[:, :, None]
        return z.max(0)

    def una_pieza(self, pieza) -> float:
        """Lo que hace la línea con una pieza (para medir la latencia)."""
        return float(self.puntajes_vistas([pieza])[0].max())

