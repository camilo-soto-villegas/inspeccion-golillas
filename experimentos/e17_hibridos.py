"""e17: los híbridos del ADR 0029, por fusión Bonferroni conformal de puntajes ya guardados (#14).

No reentrena nada: lee los puntajes de las que calibran y de la prueba que dejaron e13 (v8) y e15, y aplica
`golillas.fusion` (cada componente con su umbral conformal a α/K, corregido por sus no medidas; la pieza se
retira si cualquier componente la retira o no la mide).

- `--golillas [--sufijo _v8]`: los dos híbridos fijados en el ADR 0029 en cada golilla de MANTA, con la regla
  de elección del ADR 0017 (AIAG «aceptable» y ≤ 100 ms en CPU, latencia en serie). Con `--sufijo
  _v8_1vista`, los componentes de IA salen del brazo de 1 vista y las clásicas de la corrida de 5 vistas
  (miden solo la vista de arriba en las dos). `--reemplaza metodo=_sufijo` toma ese método de una corrida
  repetida por una falla de infraestructura (Dinomaly de 1 vista, CUBLAS, ADR 0029); se anota en la tabla.
- `--tableta-forma` (en norea-node, CPU): ajusta `forma` con las 289 que ajustan de la tableta roja, puntúa
  las 1.000 que calibran y la prueba, y guarda los puntajes (exploratorio, ADR 0026 y 0029).
- `--tableta`: `forma` sola y fusionada con Dinomaly sin recorte y con AnomalyDINO a 350 px (e15 parte B).
  Exploratorio: la prueba de la tableta ya se abrió en e14; no cambia el ADR 0024.
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from golillas import corrida, fusion
from golillas.datos import RESULTADOS
from golillas.decision import clase_aiag
from golillas.estadistica import cota_superior

ALFA = 0.03
MS_MAX = 100.0
HIBRIDOS = {  # ADR 0029, fijados antes de correr
    "hibrido_clasico": ("clasica_v3_6", "superficial"),
    "hibrido_completo": ("clasica_v3_6", "superficial", "dinomaly"),
}
TABLETA_HIBRIDOS = {  # ADR 0029: forma sola y fusionada con los métodos de e15 parte B
    "forma": ("forma",),
    "forma+dinomaly_sin_recorte": ("forma", "dinomaly"),
    "forma+anomalydino_350": ("forma", "anomalydino"),
}
CLASICAS = ("clasica_4", "clasica_v3_6", "superficial", "forma")


def escribir(df, nombre):
    """Guarda la tabla en resultados/ con su .meta.json (commit, comando, versiones; #21)."""
    ruta = RESULTADOS / nombre
    df.to_csv(ruta, index=False)
    corrida.guardar_json(ruta, corrida.metadatos(extra=dict(comando=sys.argv, alfa=ALFA)))


def opcion(nombre, defecto):
    return next((sys.argv[i + 1] for i, a in enumerate(sys.argv[:-1]) if a == nombre), defecto)


def fila_resultado(base, y, defectos, res, ms):
    """Conteos, tasas, cotas unilaterales, clase AIAG y detección por defecto de un híbrido."""
    ret = res.retiradas
    n_m, n_b = int(y.sum()), int((~y).sum())
    perdidas, falsas = int((~ret & y).sum()), int((ret & ~y).sum())
    f = dict(base, n_malas=n_m, perdidas=perdidas, detectadas=n_m - perdidas, n_buenas=n_b, falsas=falsas,
             sensibilidad=(n_m - perdidas) / n_m, falsa_alarma=falsas / n_b,
             cota_no_deteccion=cota_superior(perdidas, n_m), cota_falso_rechazo=cota_superior(falsas, n_b),
             clase_aiag=clase_aiag(perdidas, n_m, falsas, n_b), disparos=json.dumps(res.cuantos()), **ms)
    for d in sorted(set(defectos[y])):
        m = defectos == d
        f[f"det_{d}"] = f"{int(ret[m].sum())}/{int(m.sum())}"
    return f


def fusion_y_alfas(cal, pr):
    """Calibra la fusión, decide la prueba y devuelve el α' y las no medidas que usó cada componente."""
    fu = fusion.calibrar(cal, ALFA)
    res = fu.decidir([pr[n] for n in fu.nombres])
    info = {}
    for n, u in zip(fu.nombres, fu.umbrales):
        info[f"alfa_prima_{n}"], info[f"no_medidas_calibra_{n}"] = u.alfa_prima, u.no_medidas
    return res, info


def matrices(P, C, metodo, piezas_p, piezas_c):
    """Puntaje por pieza (máximo de vistas; ∞ si alguna no midió) de un método, alineado a las piezas dadas."""
    def vec(T, piezas):
        t = T[T.metodo == metodo].set_index("pieza")
        if t.empty:
            raise KeyError(f"no hay puntajes de {metodo}")
        V = t[[c for c in t.columns if c.startswith("s_v")]].reindex(piezas).to_numpy(float)
        V = V[:, ~np.isnan(V).all(0)]  # columnas de vistas que el método no usa
        return fusion.puntaje_pieza(V)
    return vec(C, piezas_c), vec(P, piezas_p)


# ---------------------------------------------------------------- golillas (e13 v8)
def golillas():
    suf = opcion("--sufijo", "_v8")
    reemplazos = opcion("--reemplaza", "")
    otro = dict(r.split("=", 1) for r in reemplazos.split(",") if r)
    # las clásicas miden solo la vista de arriba: sus puntajes salen siempre de la corrida de 5 vistas
    leer = {s: tuple(pd.read_csv(RESULTADOS / f"e13_metodos{x}{s}.csv") for x in ("", "_puntajes", "_calibra"))
            for s in dict.fromkeys(("_v8", suf, *otro.values()))}

    def de(metodo):
        return leer["_v8" if metodo in CLASICAS else otro.get(metodo, suf)]

    filas = []
    for conjunto in sorted(set(leer[suf][1].conjunto)):
        ref = leer[suf][1][leer[suf][1].conjunto == conjunto].drop_duplicates("pieza").set_index("pieza")
        Cref = leer[suf][2][leer[suf][2].conjunto == conjunto]
        piezas_p, piezas_c = list(ref.index), list(dict.fromkeys(Cref.pieza))
        y, defectos = ref.mala.to_numpy(bool), ref.defecto.astype(str).to_numpy()
        for nombre, comp in HIBRIDOS.items():
            cal, pr, ms = {}, {}, []
            for m in comp:
                T, P, C = (d[d.conjunto == conjunto] for d in de(m))
                cal[m], pr[m] = matrices(P, C, m, piezas_p, piezas_c)
                ms.append(float(T[T.metodo == m].ms_cpu.iloc[0]))
            res, alfas = fusion_y_alfas(cal, pr)
            lat = dict(ms_serie=fusion.latencia_serie(ms), ms_paralelo=fusion.latencia_paralelo(ms))
            f = fila_resultado(dict(conjunto=conjunto, hibrido=nombre, componentes="+".join(comp), sufijo=suf,
                                    reemplazos=reemplazos),
                               y, defectos, res, {**lat, **alfas})
            f["cumple"] = bool(f["clase_aiag"] == "aceptable" and lat["ms_serie"] <= MS_MAX)
            filas.append(f)
            print(f"{conjunto} {nombre}: detecta {f['detectadas']}/{f['n_malas']}, retira {f['falsas']}/{f['n_buenas']}"
                  f" buenas ({f['clase_aiag']}), {lat['ms_serie']:.0f} ms en serie · disparos {f['disparos']}")
    R = pd.DataFrame(filas)
    escribir(R, f"e17_hibridos{suf}.csv")
    cumplen = [h for h, g in R.groupby("hibrido") if len(g) == 2 and g.cumple.all()]
    print("cumplen en las dos golillas:", cumplen or "ninguno")


# ---------------------------------------------------------------- tableta (exploratorio)
def tableta_forma():
    """En norea-node: `forma` en la tableta roja, con las mismas particiones de e14 (vistas a 256 px)."""
    import gc

    from golillas import conjuntos, sello
    from golillas.metodos.forma import Forma

    C_ = sello.TABLETA

    def puntuar(met, fs, grupo):
        S = []
        for i in range(0, len(fs), 200):
            S.append(met.puntajes_vistas(conjuntos.piezas_de(C_, fs[i : i + 200], grupo)))
            gc.collect()
        return np.vstack(S)

    aj, ca, pr = (sello.cargar(C_, g, sello.TABLETA_RAIZ) for g in ("ajusta", "calibra", "prueba"))
    met = Forma().ajustar(conjuntos.piezas_de(C_, aj, "ajusta"))
    for nombre, fs, grupo in (("calibra", ca, "calibra"), ("puntajes", pr, "prueba")):
        S = puntuar(met, fs, grupo)
        escribir(pd.DataFrame([dict(metodo="forma", pieza=r["pieza"], mala=r["clase"] == "mala", defecto=r["defecto"],
                                    s=float(fusion.puntaje_pieza(v[None])[0]),
                                    **{f"s_v{k}": float(x) for k, x in enumerate(v)}) for r, v in zip(fs, S)]),
                 f"e17_tableta_forma_{nombre}.csv")
    print("forma en la tableta:", json.dumps(met.info, default=float), "· sin medir al ajustar:", met.sin_medir)


def tableta():
    Pf = pd.read_csv(RESULTADOS / "e17_tableta_forma_puntajes.csv")
    Cf = pd.read_csv(RESULTADOS / "e17_tableta_forma_calibra.csv")
    Pe = pd.read_csv(RESULTADOS / "e15_resolucion_puntajes.csv")
    Ce = pd.read_csv(RESULTADOS / "e15_resolucion_calibra.csv")
    P, C = pd.concat([Pf, Pe]), pd.concat([Cf, Ce])
    ref = Pf.set_index("pieza")
    piezas_p, piezas_c = list(ref.index), list(Cf.pieza)
    y, defectos = ref.mala.to_numpy(bool), ref.defecto.astype(str).to_numpy()
    filas = []
    for nombre, comp in TABLETA_HIBRIDOS.items():
        cal, pr = {}, {}
        for m in comp:
            cal[m], pr[m] = matrices(P, C, m, piezas_p, piezas_c)
        res, alfas = fusion_y_alfas(cal, pr)
        f = fila_resultado(dict(conjunto="manta_red_tablet", hibrido=nombre, componentes="+".join(comp)),
                           y, defectos, res, alfas)
        filas.append(f)
        print(f"tableta {nombre}: detecta {f['detectadas']}/{f['n_malas']} (protrusión {f.get('det_protrusion')}), "
              f"retira {f['falsas']}/{f['n_buenas']} buenas · disparos {f['disparos']}")
    escribir(pd.DataFrame(filas), "e17_tableta.csv")


if __name__ == "__main__":
    if "--golillas" in sys.argv:
        golillas()
    elif "--tableta-forma" in sys.argv:
        tableta_forma()
    elif "--tableta" in sys.argv:
        tableta()
    else:
        print(__doc__)
