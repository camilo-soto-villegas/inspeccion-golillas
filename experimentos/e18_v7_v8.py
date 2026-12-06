"""e18: la tabla v7 → v8 del ADR 0029, con el umbral α = 3 % sin corregir que solo informa.

No corre ningún método ni abre imágenes: lee lo que dejó e13 (v7 sin sufijo, v8 con `_v8`) y, para cada
método y golilla de MANTA, pone lado a lado la detección, las falsas, el AUC y la latencia de las dos corridas,
la variación entre las semillas 0, 1 y 2 de la v8, y la v8 rehecha con α = 3 % sin corregir por las no medidas.

Esa última columna estaba en el pre-registro del ADR 0029 («para comparar con la v7, solo informa») y e13 no
la escribió; se calcula aquí con los puntajes guardados de las que calibran y de la prueba, sin elegir nada.
Para no confiar a ciegas en esta reimplementación, primero rehace la decisión con el umbral α' guardado y
exige que calce pieza por pieza con la columna `retira` de e13.

Uso (solo CPU, segundos):
    python experimentos/e18_v7_v8.py [--sufijo _v8]
Escribe resultados/e18_v7_vs{SUF}.csv (con `_v8`: e18_v7_vs_v8.csv) y su .meta.json.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from golillas import corrida
from golillas.datos import RESULTADOS
from golillas.decision import clase_aiag, umbral_conformal

ALFA = 0.03
MS_MAX = 100.0


def opcion(nombre, defecto):
    return sys.argv[sys.argv.index(nombre) + 1] if nombre in sys.argv else defecto


def retira(s, u):
    """Como e13: se retira si supera el umbral o si no se pudo medir."""
    s = np.asarray(s, float)
    return ~np.isfinite(s) | (s > u)


def con_alfa_fijo(cal, pr, fila):
    """Detección y falsas con el umbral a α = 3 % sin corregir; antes rehace el umbral α' y la decisión de e13."""
    y = pr.mala.to_numpy(bool)
    r_guardado = pr.retira.to_numpy(bool)
    r_rehecho = retira(pr.s, fila.umbral)
    if not np.array_equal(r_guardado, r_rehecho):
        raise AssertionError(f"{fila.conjunto} {fila.metodo}: la decisión rehecha no calza con la de e13")
    if not np.isclose(umbral_conformal(cal.s, fila.alfa_prima), fila.umbral):
        raise AssertionError(f"{fila.conjunto} {fila.metodo}: el umbral α' rehecho no calza con el de e13")
    u3 = umbral_conformal(cal.s, ALFA)
    r3 = retira(pr.s, u3)
    tp, fp = int((r3 & y).sum()), int((r3 & ~y).sum())
    nm, nb = int(y.sum()), int((~y).sum())
    clase = clase_aiag(nm - tp, nm, fp, nb)
    return dict(umbral_3=u3, malas_3=tp, falsas_3=fp, clase_aiag_3=clase,
                cumple_3=bool(clase == "aceptable" and fila.ms_cpu <= MS_MAX))


def tabla(suf="_v8"):
    v7 = pd.read_csv(RESULTADOS / "e13_metodos.csv")
    v8 = pd.read_csv(RESULTADOS / f"e13_metodos{suf}.csv")
    sem = pd.read_csv(RESULTADOS / f"e13_semillas_resumen{suf}.csv")
    cal = pd.read_csv(RESULTADOS / f"e13_metodos_calibra{suf}.csv")
    pr = pd.read_csv(RESULTADOS / f"e13_metodos_puntajes{suf}.csv")
    filas = []
    for f in v8.itertuples():
        if not f.aplica or f.estado in ("error_ajuste", "error_calibracion", "error_inferencia"):
            continue
        a = v7[(v7.conjunto == f.conjunto) & (v7.metodo == f.metodo)]
        s = sem[(sem.conjunto == f.conjunto) & (sem.metodo == f.metodo)]
        c = cal[(cal.conjunto == f.conjunto) & (cal.metodo == f.metodo)]
        p = pr[(pr.conjunto == f.conjunto) & (pr.metodo == f.metodo)]
        fila = dict(conjunto=f.conjunto, metodo=f.metodo, familia=f.familia, n_malas=f.n_malas, n_buenas=f.n_buenas,
                    v7_malas=a.malas.iloc[0] if len(a) else np.nan,
                    v7_falsas=a.falsas.iloc[0] if len(a) else np.nan,
                    v7_auc=a.auc.iloc[0] if len(a) else np.nan,
                    v7_ms_cpu=a.ms_cpu.iloc[0] if len(a) else np.nan,
                    v7_clase=a.clase_aiag.iloc[0] if len(a) else np.nan,
                    v8_malas=f.malas, v8_falsas=f.falsas, v8_auc=f.auc, v8_ms_cpu=f.ms_cpu, v8_ms_cpu_p95=f.ms_cpu_p95,
                    v8_clase=f.clase_aiag, v8_alfa_prima=f.alfa_prima,
                    v8_cumple=bool(f.clase_aiag == "aceptable" and f.ms_cpu <= MS_MAX),
                    v8_estado=f.estado)
        if len(s):
            fila.update(semillas=int(s.n_semillas.iloc[0]),
                        sens_min=s.sensibilidad_min.iloc[0], sens_max=s.sensibilidad_max.iloc[0],
                        fa_min=s.falsa_alarma_min.iloc[0], fa_max=s.falsa_alarma_max.iloc[0],
                        auc_min=s.auc_min.iloc[0], auc_max=s.auc_max.iloc[0])
        fila.update(con_alfa_fijo(c, p, f))
        filas.append(fila)
    return pd.DataFrame(filas)


def main():
    suf = opcion("--sufijo", "_v8")
    df = tabla(suf)
    ruta = RESULTADOS / f"e18_v7_vs{suf}.csv"
    df.to_csv(ruta, index=False)
    corrida.guardar_json(ruta, corrida.metadatos(extra=dict(comando=sys.argv, alfa=ALFA, ms_max=MS_MAX)))
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(df[["conjunto", "metodo", "v7_malas", "v8_malas", "malas_3", "n_malas", "v7_falsas", "v8_falsas",
                  "falsas_3", "n_buenas", "v7_auc", "v8_auc", "v7_ms_cpu", "v8_ms_cpu"]].to_string(index=False))
    for col, nombre in (("v8_cumple", "α' (decide)"), ("cumple_3", "α = 3 % (solo informa)")):
        ok = df.groupby("metodo")[col].all()
        print(f"cumplen en las dos golillas con {nombre}: {', '.join(ok[ok].index) or 'ninguno'}")
    print(f"→ {ruta}")


if __name__ == "__main__":
    main()
