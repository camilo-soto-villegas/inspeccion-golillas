"""#3 · Riesgos exactos del SPRT truncado, y límites calibrados para que no pasen de lo nominal.

`golillas.estadistica.SPRT.exacto` calcula P(aceptar) y el número esperado de malas por programación
dinámica, sin simular. Dos planes, cada uno con los límites de Wald y con los calibrados:
- el de la v7: p0 = 2 %, p1 = 5 %, truncado en la prueba fija (386, 12). Demuestra < 5 %, no < 2 %;
- el del requisito: p0 = 0,5 %, p1 = 2 %, truncado en (523, 5) (`plan(0.005, 0.02)`, #6).

No cambia los resultados de la v7 (`v7_c2a_*`): eso espera a #4. Segundos en CPU:
    python scripts/sprt_exacto.py
Salida: resultados/sprt_exacto.csv
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from golillas.estadistica import SPRT, calibrar_sprt

RAIZ = Path(__file__).resolve().parents[1]


def fila(nombre: str, s: SPRT) -> dict:
    al, be = s.riesgos()
    n_p0, n_p1 = s.exacto(s.p0)[1], s.exacto(s.p1)[1]
    return dict(plan=nombre, p0=s.p0, p1=s.p1, a=s.a, b=s.b, n_max=s.n_max, c_max=s.c_max, alfa_real=al,
                beta_real=be, malas_si_p_0=s.exacto(0.0)[1], malas_si_p0=n_p0, malas_si_p1=n_p1,
                ahorro_si_p0=1 - n_p0 / s.n_max, ahorro_si_p1=1 - n_p1 / s.n_max, trunca_si_p0=s.exacto(s.p0)[2])


def main():
    T = pd.DataFrame([fila("v7 (2 % y 5 %), límites de Wald", SPRT.wald(0.02, 0.05)),
                      fila("v7 (2 % y 5 %), calibrado", calibrar_sprt(0.02, 0.05)),
                      fila("requisito (0,5 % y 2 %), límites de Wald", SPRT.wald(0.005, 0.02)),
                      fila("requisito (0,5 % y 2 %), calibrado", calibrar_sprt(0.005, 0.02))])
    T.to_csv(RAIZ / "resultados" / "sprt_exacto.csv", index=False)
    print(T.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
