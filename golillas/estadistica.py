"""Estadística de la guía: cotas exactas y planes de muestreo (#5, #6 y #32).

Una sola idea une las dos cosas. Con n malas revisadas y k perdidas, la **cota superior unilateral**
de Clopper-Pearson al 95 % es el valor u tal que P(X ≤ k | n, u) = 5 %. Por eso «la cota queda bajo
p_req» es lo mismo que «el plan (n, c) acepta», con c el mayor k cuya cota no pasa de p_req: el riesgo
del cliente (aceptar un inspector que pierde p_req o más) queda en 5 % o menos.

- `cota_superior`: la cota unilateral que respalda cada «con 95 % de confianza» de la guía (#5).
- `intervalo_bilateral`: el intervalo descriptivo, que es otra cosa (su cota alta es al 97,5 %).
- `n_minimo`: cuántas malas hacen falta para demostrar p < p_req perdiendo c o menos (c = 0: 149).
- `p_aceptar`: la curva OC, la probabilidad de que un inspector con no detección p pase el plan.
- `plan`: el (n, c) más chico que cumple a la vez el riesgo del cliente en p_req y el del
  fabricante en p_bueno (#6).
- `SPRT` y `calibrar_sprt`: la prueba secuencial truncada con sus riesgos exactos, y límites que los
  dejan en lo nominal (#3). `sprt_wald_aprox` es la aproximación de Wald (1945) y `repetir_sprt` pasa
  una secuencia de malas reales por la prueba sin truncar.
- `n_cero_fallas`, `plan_fijo` y `sprt_promedio`: las comparaciones del ADR 0022 (cuántas malas pide cada
  forma de aceptar un inspector).

Supone piezas independientes con la misma tasa de no detección: lo mismo que la binomial del resto
del repo.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq
from scipy.stats import beta as _beta
from scipy.stats import binom


def cota_superior(k: int, n: int, confianza: float = 0.95) -> float:
    """Cota superior unilateral exacta (Clopper-Pearson) de una tasa con k casos en n."""
    if n <= 0:
        return float("nan")
    if k >= n:
        return 1.0
    return float(_beta.ppf(confianza, k + 1, n - k))


def intervalo_bilateral(k: int, n: int, confianza: float = 0.95) -> tuple[float, float]:
    """Intervalo exacto bilateral (Clopper-Pearson): cada cola deja (1 − confianza)/2."""
    if n <= 0:
        return float("nan"), float("nan")
    a = (1 - confianza) / 2
    lo = 0.0 if k <= 0 else float(_beta.ppf(a, k, n - k + 1))
    hi = 1.0 if k >= n else float(_beta.ppf(1 - a, k + 1, n - k))
    return lo, hi


def n_minimo(p_req: float, c: int = 0, confianza: float = 0.95) -> int:
    """Menor n con el que perder c malas o menos demuestra no detección < p_req."""
    if c == 0:  # forma cerrada: (1 − p_req)^n ≤ 1 − confianza
        n = math.ceil(math.log(1 - confianza) / math.log(1 - p_req))
        return n - 1 if cota_superior(0, n - 1, confianza) <= p_req else n
    n = c + 1
    while cota_superior(c, n, confianza) > p_req:
        n += 1
    return n


def p_aceptar(n: int, c: int, p):
    """Curva OC: probabilidad de perder c malas o menos de n si la no detección real es p."""
    return binom.cdf(c, n, p)


@dataclass(frozen=True)
class Plan:
    """Revisar n malas y aceptar el inspector si pierde c o menos."""

    n: int
    c: int

    def riesgo_cliente(self, p_req: float) -> float:
        """P(aceptar | p = p_req): aceptar un inspector que pierde justo lo que ya no se acepta."""
        return float(p_aceptar(self.n, self.c, p_req))

    def riesgo_fabricante(self, p_bueno: float) -> float:
        """P(rechazar | p = p_bueno): rechazar un inspector que sí cumple."""
        return float(1 - p_aceptar(self.n, self.c, p_bueno))


def plan(p_bueno: float, p_req: float, alfa: float = 0.05, beta: float = 0.05, n_max: int = 50_000) -> Plan:
    """Menor (n, c) con riesgo del cliente ≤ beta en p_req y riesgo del fabricante ≤ alfa en p_bueno.

    Para cada n, c es el mayor número de pérdidas que todavía cumple el riesgo del cliente (equivale a
    que la cota unilateral al 1 − beta quede bajo p_req); el plan sirve si, con ese c, un inspector
    con no detección p_bueno pasa con probabilidad ≥ 1 − alfa.
    """
    if not 0 <= p_bueno < p_req < 1:
        raise ValueError("hace falta 0 ≤ p_bueno < p_req < 1")
    for n in range(1, n_max + 1):
        c = int(binom.ppf(beta, n, p_req))  # menor c con P(X ≤ c | p_req) ≥ beta
        if binom.cdf(c, n, p_req) > beta:
            c -= 1
        if c >= 0 and binom.cdf(c, n, p_bueno) >= 1 - alfa:
            return Plan(n, c)
    raise ValueError(f"no hay plan con n ≤ {n_max}")


# ---------------------------------------------------------------- SPRT truncado, exacto (#3)
@dataclass(frozen=True)
class SPRT:
    """Prueba secuencial de Wald para la no detección, truncada.

    Cada mala perdida suma log(p1/p0) y cada detectada suma log((1 − p1)/(1 − p0)). Se rechaza el
    inspector si la suma llega a `a` y se acepta si baja a `b`. Si a las `n_max` malas no hay
    decisión, se acepta con `c_max` perdidas o menos (la prueba fija). Con los límites de Wald,
    a = log((1 − β)/α) y b = log(β/(1 − α)), los riesgos reales no quedan en α y β.
    """

    p0: float
    p1: float
    a: float
    b: float
    n_max: int
    c_max: int

    @classmethod
    def wald(cls, p0, p1, alfa=0.05, beta=0.05, n_max=None, c_max=None) -> SPRT:
        """Límites de Wald (1945); sin truncamiento dado, el de la prueba fija `plan(p0, p1)`."""
        if n_max is None:
            f = plan(p0, p1, alfa, beta)
            n_max, c_max = f.n, f.c
        return cls(p0, p1, math.log((1 - beta) / alfa), math.log(beta / (1 - alfa)), n_max, c_max)

    def exacto(self, p: float) -> tuple[float, float, float]:
        """(P(aceptar), número esperado de malas, P(llegar a n_max sin decidir)) si la no detección es p.

        Programación dinámica sobre (malas revisadas, perdidas): es exacto, sin simulación.
        """
        zp, zd = math.log(self.p1 / self.p0), math.log((1 - self.p1) / (1 - self.p0))
        d = np.arange(self.n_max + 1)
        abiertos = np.zeros(self.n_max + 1)
        abiertos[0] = 1.0
        acepta = n_esp = 0.0
        for n in range(1, self.n_max + 1):
            nuevo = abiertos * (1 - p)
            nuevo[1:] += abiertos[:-1] * p
            llr = d * zp + (n - d) * zd
            rechaza_ahora, acepta_ahora = (llr >= self.a) & (d <= n), (llr <= self.b) & (d <= n)
            pr, pa = float(nuevo[rechaza_ahora].sum()), float(nuevo[acepta_ahora].sum())
            acepta += pa
            n_esp += n * (pr + pa)
            nuevo[rechaza_ahora | acepta_ahora] = 0.0
            abiertos = nuevo
        trunca = float(abiertos.sum())
        return acepta + float(abiertos[: self.c_max + 1].sum()), n_esp + self.n_max * trunca, trunca

    def recorrer(self, perdidas) -> tuple[str, int, int]:
        """Pasa malas reales en orden (True = perdida): (decisión, malas usadas, perdidas hasta ahí).

        La decisión es «acepta» o «rechaza»; si se llega a n_max sin cruzar un límite, decide la
        prueba fija (c_max perdidas o menos acepta). Si las malas se acaban antes, «sin decisión».
        """
        zp, zd = math.log(self.p1 / self.p0), math.log((1 - self.p1) / (1 - self.p0))
        llr, d, n = 0.0, 0, 0
        for n, perdida in enumerate(perdidas, start=1):
            d += bool(perdida)
            llr += zp if perdida else zd
            if llr >= self.a:
                return "rechaza", n, d
            if llr <= self.b:
                return "acepta", n, d
            if n == self.n_max:
                return ("acepta" if d <= self.c_max else "rechaza"), n, d
        return "sin decisión", n, d

    def riesgos(self) -> tuple[float, float]:
        """(α real: rechazar si p = p0, β real: aceptar si p = p1), exactos."""
        return 1 - self.exacto(self.p0)[0], self.exacto(self.p1)[0]


def calibrar_sprt(p0, p1, alfa=0.05, beta=0.05, paso=0.01, n_max=None, c_max=None) -> SPRT:
    """SPRT truncado con α y β reales ≤ los nominales: abre los límites de Wald lo justo.

    Sube `a` (más difícil rechazar) hasta que el α exacto cumple y baja `b` (más difícil aceptar)
    hasta que el β exacto cumple, por bisección en una grilla de `paso`, y repite hasta que cumplen
    los dos. Siempre termina: con límites muy abiertos el SPRT se vuelve la prueba fija, que cumple.
    """
    s = SPRT.wald(p0, p1, alfa, beta, n_max, c_max)
    a, b = s.a, s.b

    def con(a_, b_):
        return SPRT(p0, p1, a_, b_, s.n_max, s.c_max)

    def bisecar(cumple, lo, hi):  # menor k en [lo, hi] con cumple(k); cumple(hi) es cierto
        while lo < hi:
            m = (lo + hi) // 2
            lo, hi = (lo, m) if cumple(m) else (m + 1, hi)
        return lo

    tope = int(round(10 / paso))
    for _ in range(50):
        al, be = con(a, b).riesgos()
        if al <= alfa and be <= beta:
            return con(a, b)
        if al > alfa:
            a += paso * bisecar(lambda k, a0=a, b0=b: 1 - con(a0 + paso * k, b0).exacto(p0)[0] <= alfa, 0, tope)
        if con(a, b).exacto(p1)[0] > beta:
            b -= paso * bisecar(lambda k, a0=a, b0=b: con(a0, b0 - paso * k).exacto(p1)[0] <= beta, 0, tope)
    raise RuntimeError("no se calibró en 50 vueltas")


def sprt_wald_aprox(p: float, p0: float, p1: float, a: float, b: float) -> tuple[float, float]:
    """(probabilidad de aceptar, malas promedio) con las aproximaciones de Wald (1945), sin truncar.

    Ignoran el exceso sobre los límites: sirven de referencia, no de garantía (para eso, `SPRT.exacto`).
    """
    z_pierde, z_detecta = math.log(p1 / p0), math.log((1 - p1) / (1 - p0))
    ez = p * z_pierde + (1 - p) * z_detecta
    if p == 0:
        return 1.0, b / z_detecta
    if abs(ez) < 1e-12:  # h = 0: el caso límite de Wald
        return a / (a - b), -a * b / (p * z_pierde**2 + (1 - p) * z_detecta**2)

    def g(h: float) -> float:
        return p * (p1 / p0) ** h + (1 - p) * ((1 - p1) / (1 - p0)) ** h - 1

    h = brentq(g, 1e-9, 60) if ez < 0 else brentq(g, -60, -1e-9)
    ea, eb = np.exp(a * h), np.exp(b * h)
    acepta = (ea - 1) / (ea - eb)
    return float(acepta), float((acepta * b + (1 - acepta) * a) / ez)


def repetir_sprt(perdida, p0: float, p1: float, a: float, b: float) -> dict:
    """Pasa una secuencia de malas (True = perdida) por el SPRT sin truncar: decisión, mala y pérdidas al decidir."""
    z_pierde, z_detecta = math.log(p1 / p0), math.log((1 - p1) / (1 - p0))
    llr, d = 0.0, 0
    for n, x in enumerate(perdida, start=1):
        llr += z_pierde if x else z_detecta
        d += int(x)
        if llr >= a:
            return dict(decision="rechaza", en_mala=n, perdidas_al_decidir=d)
        if llr <= b:
            return dict(decision="acepta", en_mala=n, perdidas_al_decidir=d)
    return dict(decision="sin decisión", en_mala=np.nan, perdidas_al_decidir=d)


# ---------------------------------------------------------------- comparaciones del ADR 0022
def n_cero_fallas(p0: float, alfa: float = 0.05) -> int:
    """Menor n con (1 − p0)^n ≤ alfa, por búsqueda directa (la forma cerrada es `n_minimo(p0, 0)`)."""
    n = 1
    while (1 - p0) ** n > alfa:
        n += 1
    return n


def plan_fijo(p0: float, p1: float, alfa: float = 0.05, beta: float = 0.05) -> tuple[int, int]:
    """Menor (n, c) que acepta con prob. ≥ 1 − alfa si p = p0 y con prob. ≤ beta si p = p1 (binomial exacta).

    Distinto de `plan`: aquí el riesgo del fabricante se fija en p0 y se pide que el del cliente en p1 no
    pase de beta, sin forzar que c sea el mayor posible.
    """
    for n in range(1, 5000):
        c = int(binom.ppf(1 - alfa, n, p0))  # menor c con P(X ≤ c | p0) ≥ 1 − alfa
        if binom.cdf(c, n, p1) <= beta:
            return n, c
    raise ValueError("no hay n bajo 5000")


def sprt_promedio(p0: float, p1: float, alfa: float = 0.05, beta: float = 0.05) -> tuple[float, float]:
    """Malas promedio del SPRT si p = p0 y si p = p1, con las aproximaciones de Wald (1945)."""
    a = math.log((1 - beta) / alfa)  # límite para rechazar el inspector
    b = math.log(beta / (1 - alfa))  # límite para aceptarlo
    z_pierde = math.log(p1 / p0)
    z_detecta = math.log((1 - p1) / (1 - p0))
    e0 = p0 * z_pierde + (1 - p0) * z_detecta
    e1 = p1 * z_pierde + (1 - p1) * z_detecta
    return ((1 - alfa) * b + alfa * a) / e0, (beta * b + (1 - beta) * a) / e1


# ---------------------------------------------------------------- falso rechazo con no medidas (#7)
def alfa_con_no_medidas(alfa: float, no_medidas: int, n: int, confianza: float = 0.95) -> float:
    """α para el umbral conformal de las buenas medibles, de modo que el falso rechazo TOTAL no pase de alfa.

    El umbral conformal garantiza P(retirar | medida) ≤ α' solo para las buenas que se pudieron medir;
    las no medidas se retiran siempre (#2). El total es q + (1 − q)·α', con q la fracción de buenas no
    medibles. Con q acotada por su cota unilateral (no_medidas de n buenas de calibración), α' =
    (alfa − q)/(1 − q) deja el total ≤ alfa con la confianza dada. Si q ≥ alfa no hay α' posible y
    devuelve 0: el umbral conformal sale ∞, y ninguna pieza se aprueba (sin umbral).
    """
    q = cota_superior(no_medidas, n, confianza)
    return max(0.0, (alfa - q) / (1 - q)) if q < 1 else 0.0


def falso_rechazo(estados_buenas, confianza: float = 0.95) -> dict:
    """Falso rechazo de un grupo de buenas, separado por fuente y total, cada uno con su cota unilateral.

    - por medición: las no evaluables (sin medir o con NaN);
    - por decisión: las medibles que superan el umbral;
    - total: todas las que no se aprueban. Es el que se compara con el 5 % (#7).
    Sin umbral no hay decisión que contar: devuelve solo n y sin_umbral = True.
    """
    from .decision import Estado

    est = list(estados_buenas)
    n = len(est)
    if any(e is Estado.SIN_UMBRAL for e in est):
        return dict(n=n, sin_umbral=True)
    ne = sum(e is Estado.NO_EVALUABLE for e in est)
    dec = sum(e is Estado.RETIRAR for e in est)
    medibles = n - ne
    return dict(n=n, sin_umbral=False, no_evaluables=ne, retiradas_por_decision=dec, retiradas=ne + dec,
                tasa_medicion=ne / n if n else float("nan"), cota_medicion=cota_superior(ne, n, confianza),
                tasa_decision=dec / medibles if medibles else float("nan"),
                cota_decision=cota_superior(dec, medibles, confianza),
                tasa_total=(ne + dec) / n if n else float("nan"), cota_total=cota_superior(ne + dec, n, confianza))
