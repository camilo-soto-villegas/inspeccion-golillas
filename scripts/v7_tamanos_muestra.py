"""Cuántas malas pide cada forma de aceptar un inspector (ADR 0022, filtro de la rama B).

Compara, para la tasa de no detección p de un inspector:

- La cuenta de cero fallas: n malas sin perder ninguna demuestran p < p0 con confianza 1 - alfa.
- Una prueba de tamaño fijo con zona de indiferencia: acepta el inspector si pierde c malas o
  menos de n. Debe aceptar con probabilidad >= 1 - alfa cuando p = p0 y con probabilidad
  <= beta cuando p = p1. Se busca el n más chico con la binomial exacta.
- La prueba secuencial de Wald (SPRT) con los mismos p0, p1, alfa y beta: cuántas malas revisa
  en promedio antes de decidir, con las aproximaciones de Wald (1945), que ignoran el exceso
  sobre los límites.

Solo calcula; no lee datos. Uso: python scripts/v7_tamanos_muestra.py
"""

from math import log

from scipy.stats import binom

ALFA = 0.05  # riesgo de rechazar un inspector bueno (95 % de confianza, como el resto del repo)
BETA = 0.05  # riesgo de aceptar uno malo; igual a alfa para que la comparación sea simétrica

# (p0, p1): no detección aceptable y no detección que ya no se acepta.
# 2 % y 5 % son los límites «aceptable» y «marginal» del AIAG (ADR 0017); los otros dos pares
# muestran cómo cambia el tamaño con la zona de indiferencia.
PARES = [(0.02, 0.05), (0.005, 0.02), (0.01, 0.05)]


def cero_fallas(p0: float, alfa: float = ALFA) -> int:
    """Menor n con (1 - p0)^n <= alfa."""
    n = 1
    while (1 - p0) ** n > alfa:
        n += 1
    return n


def fijo(p0: float, p1: float, alfa: float = ALFA, beta: float = BETA) -> tuple[int, int]:
    """Menor (n, c) que cumple los dos riesgos con la binomial exacta."""
    for n in range(1, 5000):
        c = int(binom.ppf(1 - alfa, n, p0))  # menor c con P(X <= c | p0) >= 1 - alfa
        if binom.cdf(c, n, p1) <= beta:
            return n, c
    raise ValueError("no hay n bajo 5000")


def sprt_promedio(p0: float, p1: float, alfa: float = ALFA, beta: float = BETA) -> tuple[float, float]:
    """Número promedio de malas que revisa el SPRT si p = p0 y si p = p1 (Wald, 1945)."""
    a = log((1 - beta) / alfa)  # límite para rechazar el inspector
    b = log(beta / (1 - alfa))  # límite para aceptarlo
    z_pierde = log(p1 / p0)
    z_detecta = log((1 - p1) / (1 - p0))
    e0 = p0 * z_pierde + (1 - p0) * z_detecta
    e1 = p1 * z_pierde + (1 - p1) * z_detecta
    return ((1 - alfa) * b + alfa * a) / e0, (beta * b + (1 - beta) * a) / e1


if __name__ == "__main__":
    print(f"Cero fallas, no detección < 2 % con 95 %: {cero_fallas(0.02)} malas")
    for p0, p1 in PARES:
        n, c = fijo(p0, p1)
        m0, m1 = sprt_promedio(p0, p1)
        print(
            f"p0 = {p0:.1%}, p1 = {p1:.1%}: fijo {n} malas (acepta con {c} perdidas o menos); "
            f"SPRT en promedio {m0:.0f} si p = p0 y {m1:.0f} si p = p1"
        )
