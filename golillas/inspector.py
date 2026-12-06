"""El inspector final: la cadena de los 6 procesos con las técnicas que ganaron.

    from golillas.inspector import Inspector
    r = Inspector().inspeccionar(cv2.imread("foto.jpg"))
    print(r.estado, r.aprobada, r.razones, r.ms_total)

Decide con `decision.estado` (#2), la misma regla de e13: una pieza con algún rasgo sin medir queda
NO_EVALUABLE y un umbral no finito deja SIN_UMBRAL; ninguna de las dos se aprueba.

Lo que ve una línea (#30) son cuatro veredictos (`Resultado.veredicto`): APROBADA, RETIRAR, SIN_PIEZA
(cuadro vacío: la cámara se disparó sin golilla; no es una mala) y NO_EVALUABLE (no se pudo medir, la
calibración no sirve o la pieza queda fuera del dominio calibrado). Una imagen que no es una foto
válida (no es uint8, tiene menos de 64 px por lado o está vacía) lanza `ImagenInvalida`.

`Inspector(perfil="manta_red_washer")` adapta polaridad y escala con el perfil de `tipos/<tipo>.json`
(el mismo montaje de la visión clásica, ADR 0017) y comprueba que el radio medido esté dentro de
±25 % del que se calibró. No recalibra el modelo: la decisión sigue siendo la de `calibracion.json`.

Las técnicas y la calibración vienen de `calibracion.json`, que escribe el
experimento e06 a partir de las decisiones medidas (ver docs/adr/).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

import cv2
import numpy as np

from . import bordes, decision, medicion, preproceso, rasgos, segmentacion

CALIBRACION = Path(__file__).with_name("calibracion.json")
TIPOS = Path(__file__).with_name("tipos")
LADO_MIN = 64  # px: bajo esto el fondo estimado y el borde no tienen de dónde medir
TOL_RADIO = 0.25  # el radio medido debe quedar a ±25 % del calibrado (hoy ≈ 50 px; las 21 fotos reales: 48 a 51)
RADIO_CALIBRADO = 50.0  # px: radio exterior de las fotos del N0 v1, y al que la escala del perfil lleva cada tipo
DESV_MIN_GRIS = 2.0  # un cuadro con menos desviación que esto (de 255) es parejo: negro, blanco o gris sin pieza
FRACCION_MIN_PIEZA = 0.005  # la golilla ocupa ≈ 2 % de la foto; bajo 0,5 % no hay nada que medir

NOMBRES_HUMANOS = {
    "relleno_anillo": "falta o sobra material en el anillo",
    "excentricidad": "agujero descentrado",
    "fourier_ext": "contorno exterior irregular (deformada o con muesca)",
    "desv_int_p95": "borde del agujero dañado o cortado",
}


class ImagenInvalida(ValueError):
    """La entrada no es una foto que se pueda inspeccionar (vacía, no uint8 o demasiado chica)."""


class Veredicto(StrEnum):
    """Lo que la línea hace con la pieza (#30). Solo APROBADA la deja pasar; SIN_PIEZA no es una mala."""

    APROBADA = "APROBADA"
    RETIRAR = "RETIRAR"
    SIN_PIEZA = "SIN_PIEZA"
    NO_EVALUABLE = "NO_EVALUABLE"


def validar(img) -> np.ndarray:
    """Devuelve la foto como BGR uint8 de 3 canales, o lanza `ImagenInvalida`."""
    if not isinstance(img, np.ndarray) or img.size == 0:
        raise ImagenInvalida("imagen vacía")
    if img.dtype != np.uint8:
        raise ImagenInvalida(f"se esperaba uint8 y llegó {img.dtype}")
    if img.ndim == 3 and img.shape[2] in (3, 4):
        img = img[:, :, :3]
    elif img.ndim == 3 and img.shape[2] == 1:
        img = img[:, :, 0]
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ImagenInvalida(f"forma no soportada: {img.shape}")
    if min(img.shape[:2]) < LADO_MIN:
        raise ImagenInvalida(f"imagen de {img.shape[1]} × {img.shape[0]} px; el mínimo es {LADO_MIN} px por lado")
    return np.ascontiguousarray(img)


@dataclass
class Resultado:
    estado: decision.Estado
    puntaje: float
    umbral: float
    razones: list[str] = field(default_factory=list)
    rasgos: dict = field(default_factory=dict)
    circulo_ext: medicion.Circulo | None = None
    circulo_int: medicion.Circulo | None = None
    mascara: np.ndarray | None = None
    ms: dict = field(default_factory=dict)
    sin_pieza: bool = False

    @property
    def veredicto(self) -> Veredicto:
        if self.sin_pieza:
            return Veredicto.SIN_PIEZA
        if self.estado is decision.Estado.RETIRAR:
            return Veredicto.RETIRAR
        if self.estado is decision.Estado.APROBADA:
            return Veredicto.APROBADA
        return Veredicto.NO_EVALUABLE  # sin medir, sin umbral o fuera del dominio

    @property
    def aprobada(self) -> bool:
        return self.estado is decision.Estado.APROBADA

    @property
    def ms_total(self) -> float:
        return float(sum(self.ms.values()))


class Inspector:
    def __init__(self, calibracion: str | Path | dict | None = None, perfil: str | dict | None = None):
        if isinstance(calibracion, dict):
            cal = calibracion
        else:
            cal = json.loads(Path(calibracion or CALIBRACION).read_text(encoding="utf-8"))
        self.cal = cal
        d = cal["decisiones"]
        self.pre, self.seg, self.borde, self.ajuste = d["preproceso"], d["segmentacion"], d["bordes"], d["medicion"]
        self.nombres = cal["rasgos"]
        self.modelo = cal["modelo"]
        self.par = cal["parametros"]
        self.exp = cal["explicacion"]
        self.perfil = self._perfil(perfil)
        # polaridad y escala del tipo; sin perfil, el montaje es el de la v1
        self.invertir = bool(self.perfil["invertir"]) if self.perfil else False
        self.escala = float(self.perfil["escala"]) if self.perfil else 1.0

    @staticmethod
    def _perfil(perfil):
        if perfil is None or isinstance(perfil, dict):
            p = perfil
        else:
            ruta = TIPOS / f"{perfil}.json"
            if not ruta.is_file():
                raise ValueError(f"perfil desconocido: {perfil}. Los hay: {', '.join(tipos_disponibles())}")
            p = json.loads(ruta.read_text(encoding="utf-8"))
        if p is not None and not p.get("clasica_aplica", True):
            raise ValueError(f"la visión clásica no aplica al tipo {p.get('conjunto')} "
                             f"(mide {p.get('mide', 0):.0%} de las buenas; el ADR 0017 pide 90 %)")
        return p

    def _puntaje(self, x):
        if self.modelo.startswith("mahalanobis"):
            return float(decision.mahalanobis_desde(self.par, x)[0]), float(self.par["umbral"])
        if self.modelo == "tolerancias":
            z = np.abs(np.asarray(x, float) - np.array(self.par["mediana"])) / np.array(self.par["escala"])
            return float(np.where(np.isfinite(z), z, 1e3).max()), float(self.par["k"])
        raise ValueError(f"modelo sin soporte en el inspector: {self.modelo}")

    @property
    def umbral(self) -> float:
        return float(self.par["umbral"] if self.modelo.startswith("mahalanobis") else self.par["k"])

    def _sin_pieza(self, ms: dict, motivo: str) -> Resultado:
        return Resultado(decision.Estado.NO_EVALUABLE, float("inf"), self.umbral, [motivo], ms=ms, sin_pieza=True)

    def inspeccionar(self, img: np.ndarray) -> Resultado:
        """Inspecciona una foto. Lanza `ImagenInvalida` si no es una imagen uint8 de al menos 64 px por lado."""
        img = validar(img)
        if self.perfil:
            from .metodos.clasica import montar  # el mismo montaje (polaridad y escala) con que se calibró el tipo
            img = montar(img, self.invertir, self.escala)
        ms = {}
        t = time.perf_counter()
        g = preproceso.preprocesar(img, self.pre)
        ms["preproceso"] = (time.perf_counter() - t) * 1000
        if float(g.std()) < DESV_MIN_GRIS:
            return self._sin_pieza(ms, "cuadro parejo: no hay golilla en la imagen")
        t = time.perf_counter()
        m = segmentacion.segmentar(g, self.seg)
        ms["segmentacion"] = (time.perf_counter() - t) * 1000
        if float((m > 0).mean()) < FRACCION_MIN_PIEZA:
            return self._sin_pieza(ms, "no se encontró nada con forma de golilla en la imagen")
        t = time.perf_counter()
        pe, pi = bordes.bordes(g, m, self.borde)
        ms["bordes"] = (time.perf_counter() - t) * 1000
        t = time.perf_counter()
        ce, ci = medicion.medir(g, m, pe, pi, self.ajuste)
        ms["medicion"] = (time.perf_counter() - t) * 1000
        t = time.perf_counter()
        todos = rasgos.calcular(g, m, pe, pi, ce, ci)
        x = np.array([[todos[n] for n in self.nombres]], float)
        ms["rasgos"] = (time.perf_counter() - t) * 1000
        t = time.perf_counter()
        puntaje, umbral = self._puntaje(x)
        if not np.isfinite(x).all():
            puntaje = float("inf")  # sin medir: como la clásica de e13 (∞), queda no evaluable
        razones = []
        lo, hi = RADIO_CALIBRADO * (1 - TOL_RADIO), RADIO_CALIBRADO * (1 + TOL_RADIO)
        fuera = bool(np.isfinite(ce.r)) and not lo <= ce.r <= hi
        if fuera:
            puntaje = float("inf")  # fuera del dominio calibrado: no se opina sobre la pieza
        estado = decision.estado(puntaje, umbral)
        if fuera:
            razones.append(f"radio medido {ce.r / self.escala:.0f} px fuera del rango calibrado "
                           f"({lo / self.escala:.0f} a {hi / self.escala:.0f} px): otro tamaño o montaje")
        elif estado is decision.Estado.SIN_UMBRAL:
            razones.append("sin umbral válido: la calibración no sirve y no se aprueba ninguna pieza")
        elif estado.retira:
            z = np.abs(x[0] - np.array(self.exp["mediana"])) / np.array(self.exp["escala"])
            z = np.where(np.isfinite(z), z, 1e3)
            for i in np.argsort(-z):
                if z[i] > self.exp["k"]:
                    n = self.nombres[i]
                    razones.append(f"{NOMBRES_HUMANOS.get(n, n)} ({n}: {z[i]:.0f} desv.)"
                                   if np.isfinite(x[0, i]) else f"no se pudo medir {n}")
            if not razones:
                razones.append("no se pudo medir la pieza" if estado is decision.Estado.NO_EVALUABLE
                               else "combinación de rasgos fuera de lo normal")
        ms["decision"] = (time.perf_counter() - t) * 1000
        return Resultado(estado, puntaje, umbral, razones, todos, ce, ci, m, ms)


def tipos_disponibles() -> list[str]:
    """Nombres de los perfiles de `tipos/*.json` (para `--perfil`)."""
    return sorted(p.stem for p in TIPOS.glob("*.json"))
