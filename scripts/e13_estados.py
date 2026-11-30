"""#2 · Aplica los estados de decisión a los puntajes guardados de e13, sin volver a correr los métodos.

La decisión depende solo de los puntajes y del umbral, así que no hace falta repetir la corrida (e13 se
corre una vez más al cerrar la ola 3, #36). Para cada conjunto y método de `e13_metodos_puntajes.csv` y
`e13_informa_puntajes.csv`:
1. Recalcula el estado de cada pieza con `golillas.decision.estados`, con las vistas que el método tiene.
2. Con umbral finito, comprueba que nada cambia: `retira` de cada pieza, malas y falsas del resumen y
   detectadas por defecto. Si algo cambia, se detiene sin escribir.
3. Sin umbral, reescribe como lo haría e13 hoy: en el resumen, malas, falsas y tasas vacías y la clase
   «sin umbral» (el AUC no depende del umbral y se queda); por pieza, `retira` = True, porque nada se
   aprueba; por defecto, detectadas vacías.

Escribe solo los archivos que cambian. CPU, segundos:
    python scripts/e13_estados.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from golillas.decision import Estado, estados, retiradas

RES = Path(__file__).resolve().parents[1] / "resultados"
SIN_UMBRAL = "sin umbral"  # el mismo texto que escribe e13 en clase_aiag
TASAS = ["no_deteccion", "no_deteccion_lo", "no_deteccion_hi", "falsa_alarma", "falsa_alarma_lo", "falsa_alarma_hi",
         "sensibilidad", "especificidad", "precision", "f1", "efectividad"]


def revisar(nombre: str) -> list[str]:
    """Aplica los estados a una corrida (`metodos` o `informa`); devuelve qué cambió."""
    rutas = {k: RES / f"e13_{nombre}{k}.csv" for k in ("", "_puntajes", "_por_defecto")}
    T, P, D = (pd.read_csv(r) for r in rutas.values())
    D["detectadas"] = D.detectadas.astype("Int64")  # entero con vacío: las filas que no cambian quedan iguales
    T0, P0, D0 = T.copy(), P.copy(), D.copy()
    vistas = [c for c in P.columns if c.startswith("s_v")]
    cambios, errores = [], []
    for (c, m), g in P.groupby(["conjunto", "metodo"], sort=False):
        S = g[[v for v in vistas if g[v].notna().any()]].to_numpy(float)
        u = float(g.umbral.iloc[0])
        est = estados(S, u)
        retira, mala = retiradas(est), g.mala.to_numpy(bool)
        fila = (T.conjunto == c) & (T.metodo == m)
        por_def = (D.conjunto == c) & (D.metodo == m)
        if all(e is Estado.SIN_UMBRAL for e in est):
            T.loc[fila, ["malas", "falsas", *TASAS]] = np.nan
            T.loc[fila, "clase_aiag"] = SIN_UMBRAL
            P.loc[g.index, "retira"] = True
            D.loc[por_def, "detectadas"] = np.nan
            cambios.append(f"{c} · {m}: sin umbral ({mala.sum()} malas, {(~mala).sum()} buenas); nada se aprueba")
            continue
        if not (g.retira.to_numpy(bool) == retira).all():
            errores.append(f"{c} · {m}: cambia `retira` en {(g.retira.to_numpy(bool) != retira).sum()} piezas")
        r = T[fila].iloc[0]
        if (r.malas, r.falsas) != (int((retira & mala).sum()), int((retira & ~mala).sum())):
            errores.append(f"{c} · {m}: cambian malas o falsas del resumen")
        for d in D[por_def].itertuples():
            if d.detectadas != int((retira & mala & (g.defecto == d.defecto).to_numpy()).sum()):
                errores.append(f"{c} · {m} · {d.defecto}: cambian las detectadas")
        n_ne = sum(e is Estado.NO_EVALUABLE for e in est)
        if n_ne:
            cambios.append(f"{c} · {m}: {n_ne} piezas no evaluables, ya retiradas (sin cambio)")
    if errores:
        sys.exit(f"e13_{nombre}: la regla nueva cambia decisiones con umbral finito; no se escribe nada:\n"
                 + "\n".join(errores))
    for ruta, (nuevo, viejo) in zip(rutas.values(), ((T, T0), (P, P0), (D, D0))):
        if not nuevo.equals(viejo):
            nuevo.to_csv(ruta, index=False)
            cambios.append(f"escrito {ruta.name}")
    return cambios


def main():
    for nombre in ("metodos", "informa"):
        print(f"== e13_{nombre}")
        for linea in revisar(nombre) or ["sin cambios"]:
            print("  " + linea)


if __name__ == "__main__":
    main()
