"""Fusión de detectores (#14): Bonferroni conformal sobre puntajes ya guardados, sin reentrenar.

Un detector híbrido junta K componentes (la geométrica, la superficial, una red, `forma`…). Cada
uno da un puntaje por pieza (más alto = más raro). La regla:

1. Las no medidas se corrigen UNA vez, por la unión (ADR 0029): q = cota unilateral de la fracción de
   buenas que algún componente no mide, α' = `alfa_con_no_medidas(α, …)`. Cada componente k tiene su
   umbral conformal a α'/K, calculado solo con sus puntajes de las buenas que calibran
   (`golillas.decision.umbral_conformal`).
2. Una pieza se retira si **cualquier** componente supera su umbral o no la pudo medir (∞ o NaN).
   Nunca se aprueba una pieza que algún componente no midió (#2, NO_EVALUABLE).

Garantía (cota de la unión). Sea U «algún componente no mide la buena» y A_k «el componente k la mide y
la retira». Las no medidas se retiran siempre: P(U) ≤ q. El umbral conformal deja P(A_k | medida) ≤ α'/K
si la buena es intercambiable con las que calibran. Por la cota de la unión

    P(falso rechazo) ≤ P(U) + (1 − q)·Σ α'/K ≤ q + (1 − q)·α' = α,

sin suponer nada de la dependencia entre componentes. Es conservadora: con componentes
independientes el falso rechazo real es 1 − (1 − α/K)^K, algo menor que α; con componentes muy
correlacionados llega a α/K·(1…K) y queda lejos de α. El precio es sensibilidad: cada componente
decide a un α/K más exigente. Si α/K < 1/(n+1) el umbral de ese componente no existe (∞): no hay
umbral y no se aprueba nada (`Estado.SIN_UMBRAL`).

Entrada: por componente, un puntaje por pieza (para un método con varias vistas, el máximo de sus
vistas: `puntaje_pieza`). Los vectores van alineados por pieza. Todo es de NumPy: se puede fusionar
desde los CSV de puntajes de e14 y e15 sin cargar ningún modelo.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np

from golillas.decision import Estado, estados, retiradas, umbral_conformal
from golillas.estadistica import alfa_con_no_medidas


def puntaje_pieza(S) -> np.ndarray:
    """Puntaje de cada pieza a partir de la matriz piezas × vistas: el máximo; ∞ si alguna vista no es finita."""
    S = np.asarray(S, float)
    if S.ndim == 1:
        S = S[:, None]
    return np.where(np.isfinite(S).all(1), S.max(1), np.inf)


def _limpio(p) -> np.ndarray:
    """Puntajes de un componente como vector; NaN y −∞ pasan a ∞ (no medida)."""
    p = np.asarray(p, float).ravel()
    return np.where(np.isnan(p) | (p == -np.inf), np.inf, p)


@dataclass(frozen=True)
class Umbral:
    """Umbral de un componente: α/K pedido, α' tras corregir las no medidas, y el umbral (∞ si no existe)."""

    alfa_componente: float
    alfa_prima: float
    umbral: float
    no_medidas: int
    n: int


def umbral_componente(calibracion, alfa_componente: float, corregir_no_medidas: bool = True) -> Umbral:
    """Umbral conformal de un componente con los puntajes de las buenas que calibran.

    Las no medidas (∞ o NaN) no calibran el umbral, pero bajan α' (`alfa_con_no_medidas`) para que el
    falso rechazo total del componente, medidas y no medidas, no pase de `alfa_componente`.
    """
    c = _limpio(calibracion)
    nm = int((~np.isfinite(c)).sum())
    a = alfa_con_no_medidas(alfa_componente, nm, len(c)) if corregir_no_medidas else alfa_componente
    return Umbral(alfa_componente, a, umbral_conformal(c, a), nm, len(c))


@dataclass(frozen=True)
class Fusion:
    """Fusión ya calibrada: un umbral por componente. `decidir` no reentrena nada."""

    nombres: tuple
    alfa: float
    umbrales: tuple  # de `Umbral`, uno por componente

    @property
    def k(self) -> int:
        return len(self.nombres)

    def decidir(self, puntajes: Sequence) -> Resultado:
        """Estado de cada pieza a partir de un vector de puntajes por componente (en el orden de `nombres`)."""
        if len(puntajes) != self.k:
            raise ValueError(f"se esperaban {self.k} componentes y llegaron {len(puntajes)}")
        S = np.column_stack([_limpio(p) for p in puntajes])  # piezas × K
        u = np.array([x.umbral for x in self.umbrales])
        no_medida = ~np.isfinite(S)
        supera = np.where(no_medida, False, S > u[None, :])
        disparo = no_medida | supera
        # `estados` por componente (misma regla de #2) y luego el peor: SIN_UMBRAL > NO_EVALUABLE > RETIRAR > APROBADA
        por_k = [estados(S[:, j], u[j]) for j in range(self.k)]
        est = np.empty(len(S), dtype=object)
        for i in range(len(S)):
            e = {c[i] for c in por_k}
            peor = (Estado.SIN_UMBRAL, Estado.NO_EVALUABLE, Estado.RETIRAR)
            est[i] = next((x for x in peor if x in e), Estado.APROBADA)
        return Resultado(self.nombres, est, disparo, no_medida)


@dataclass(frozen=True)
class Resultado:
    nombres: tuple
    estados: np.ndarray  # un `Estado` por pieza
    disparo: np.ndarray  # piezas × K, True donde el componente retira o no midió
    no_medida: np.ndarray  # piezas × K, True donde el componente no midió

    @property
    def retiradas(self) -> np.ndarray:
        return retiradas(self.estados)

    def culpables(self, i: int) -> list[str]:
        """Los componentes que dispararon en la pieza i (vacío si se aprueba)."""
        return [n for n, d in zip(self.nombres, self.disparo[i]) if d]

    def cuantos(self) -> dict:
        """Cuántas piezas retiró cada componente (solo o con otros)."""
        return {n: int(d) for n, d in zip(self.nombres, self.disparo.sum(0))}


def calibrar(calibracion: dict, alfa: float, corregir_no_medidas: bool = True) -> Fusion:
    """Calibra la fusión Bonferroni conformal.

    `calibracion`: {nombre del componente: puntajes de las buenas que calibran}, vectores alineados por pieza
    (todos del mismo largo). `alfa`: el falso rechazo total máximo del híbrido; cada componente usa alfa/K.
    """
    if not calibracion:
        raise ValueError("hace falta al menos un componente")
    if not 0 < alfa < 1:
        raise ValueError("alfa debe estar entre 0 y 1")
    largos = {len(np.asarray(v).ravel()) for v in calibracion.values()}
    if len(largos) != 1:
        raise ValueError("los componentes deben calibrar con las mismas piezas (vectores alineados)")
    k = len(calibracion)
    # la corrección por no medidas se hace UNA vez, por la unión (ADR 0029): una buena que algún componente no
    # mide se retira siempre; con q acotada por su cota unilateral, α' = alfa_con_no_medidas(α, no medidas por
    # alguno, n) y cada componente usa α'/K. Falso rechazo total ≤ q + (1 − q)·α' ≤ α por la cota de la unión.
    # Corregir componente por componente pagaría la cota de q K veces y, con pocas buenas, dejaría sin umbral.
    if corregir_no_medidas:
        C = np.column_stack([_limpio(v) for v in calibracion.values()])
        a = alfa_con_no_medidas(alfa, int((~np.isfinite(C).all(1)).sum()), C.shape[0])
    else:
        a = alfa
    u = tuple(replace(umbral_componente(v, a / k, corregir_no_medidas=False), alfa_componente=alfa / k)
              for v in calibracion.values())
    return Fusion(tuple(calibracion), float(alfa), u)


def fusionar(calibracion: dict, prueba: dict, alfa: float, corregir_no_medidas: bool = True) -> Resultado:
    """Calibra con las buenas y decide la prueba: `prueba` tiene los mismos componentes que `calibracion`."""
    if set(prueba) != set(calibracion):
        raise ValueError("calibración y prueba deben tener los mismos componentes")
    f = calibrar(calibracion, alfa, corregir_no_medidas)
    return f.decidir([prueba[n] for n in f.nombres])


def falso_rechazo_independientes(alfa: float, k: int) -> float:
    """Falso rechazo exacto con K componentes independientes, cada uno a α/K: 1 − (1 − α/K)^K ≤ α."""
    return 1.0 - (1.0 - alfa / k) ** k


def latencia_serie(latencias: Sequence[float]) -> float:
    """Latencia del híbrido si los componentes corren uno tras otro: la suma."""
    return float(np.sum(_latencias(latencias)))


def latencia_paralelo(latencias: Sequence[float]) -> float:
    """Latencia del híbrido si los componentes corren a la vez (sin contar el costo de coordinar): el máximo."""
    return float(np.max(_latencias(latencias)))


def _latencias(latencias) -> np.ndarray:
    x = np.asarray(latencias, float).ravel()
    if x.size == 0 or not np.isfinite(x).all() or (x < 0).any():
        raise ValueError("las latencias deben ser números finitos no negativos y haber al menos una")
    return x
