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

from golillas.estadistica import n_cero_fallas, plan_fijo, sprt_promedio

ALFA = 0.05  # riesgo de rechazar un inspector bueno (95 % de confianza, como el resto del repo)
BETA = 0.05  # riesgo de aceptar uno malo; igual a alfa para que la comparación sea simétrica

# (p0, p1): no detección aceptable y no detección que ya no se acepta.
# 2 % y 5 % son los límites «aceptable» y «marginal» del AIAG (ADR 0017); los otros dos pares
# muestran cómo cambia el tamaño con la zona de indiferencia.
PARES = [(0.02, 0.05), (0.005, 0.02), (0.01, 0.05)]


if __name__ == "__main__":
    print(f"Cero fallas, no detección < 2 % con 95 %: {n_cero_fallas(0.02)} malas")
    for p0, p1 in PARES:
        n, c = plan_fijo(p0, p1)
        m0, m1 = sprt_promedio(p0, p1)
        print(
            f"p0 = {p0:.1%}, p1 = {p1:.1%}: fijo {n} malas (acepta con {c} perdidas o menos); "
            f"SPRT en promedio {m0:.0f} si p = p0 y {m1:.0f} si p = p1"
        )
