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

Supone piezas independientes con la misma tasa de no detección: lo mismo que la binomial del resto
del repo.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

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
