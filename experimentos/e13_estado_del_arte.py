"""N0 v2 y N1 v5 · e13: estado del arte, visión clásica contra IA, en dos golillas de MANTA (ADR 0017).

Protocolo (ADR 0017, fijado antes de bajar los sets de prueba), por cada tipo que decide:
1. Perfil del tipo con las buenas que ajustan (`--perfil`, en un commit antes de la corrida):
   vista de arriba, polaridad y escala para la clásica, y si la clásica aplica (mide ≥ 90 %).
2. Partición sellada (data/sellos/): las buenas de entrenamiento, mitad ajusta y mitad calibra.
3. Cada método se ajusta con las que ajustan, con su configuración por defecto.
4. Puntaje de una pieza: el máximo de sus 5 vistas en la IA; la vista de arriba en la clásica
   (sin medir = ∞: se retira siempre y no calibra). Con `--vistas 1` la IA usa la misma vista de
   arriba que la clásica (diseño factorial del #8); con `--vistas 5`, lo de siempre.
5. Umbral conformal partido con α = 3 % sobre las que calibran; se retira si el puntaje lo supera.
   Desde #2 decide `golillas.decision.estados`: una pieza con algún puntaje no finito queda no
   evaluable y se retira, y sin umbral (∞) la fila dice «sin umbral» en vez de 0 detectadas.
6. La prueba se corre una sola vez.

Criterio: en cada tipo que decide, no detección ≤ 2 % y falsas ≤ 5 % (clase «aceptable» del
AIAG), y ≤ 100 ms por pieza en la CPU del servidor (mediana de 50 piezas que ajustan, 4 hilos,
con las 5 vistas). La latencia guarda también p95, p99 y el máximo (#22): el plazo; la capacidad en
piezas/s con N = 1 y N = 4 trabajadores es una columna calculada y TEÓRICA (N × 1000 / media, sin contención).
Entre los que cumplen, gana la mayor detección media; empate (≤ 2 puntos):
clásica, sin entrenamiento, con entrenamiento, texto; después, el más rápido. Si ninguno cumple,
«ninguno cumple», no se adopta nada, y la tabla se publica igual con la clase AIAG de cada uno.
Guarda la decisión «enfoque_v5».

Uso (en norea-node, con el entorno de anomalib; mirar `nvidia-smi` antes):
    python experimentos/e13_estado_del_arte.py --perfil     # paso 1 (solo las que ajustan)
    python experimentos/e13_estado_del_arte.py --control    # el PatchCore propio repite e12 en Kaggle
    python experimentos/e13_estado_del_arte.py --humo --sufijo _v8   # el flujo completo con piezas de mentira
    python experimentos/e13_estado_del_arte.py --sufijo _v8          # la corrida única que decide
    python experimentos/e13_estado_del_arte.py --informa    # después: Roboflow, Kaggle y Edge Impulse
    python experimentos/e13_estado_del_arte.py --pocas      # después: la curva de pocas muestras
    python experimentos/e13_estado_del_arte.py --figuras    # rehace los gráficos con lo guardado

Opciones (se pueden combinar con la corrida, el humo y `--figuras`):
    --sufijo _v8       todo lo que se escribe lleva el sufijo; sin él, la corrida se niega a pisar los resultados
                       que ya existen (la v7). El humo escribe con `_humo` antes del sufijo
    --metodos a,b      solo esos métodos; la corrida queda «parcial» y NO guarda la decisión enfoque_v5
    --vistas 1|5       vistas de la IA (1 = la vista de arriba de la clásica; por defecto 5)
    --semillas 0,1,2   repite con esas semillas los métodos con entrenamiento o azar (sin_entrenamiento y
                       con_entrenamiento) y escribe e13_semillas y e13_semillas_resumen (#18). SOLO INFORMA:
                       la decisión sale de la corrida con semilla 0
    --pasos N          pasos de Dinomaly (5.000 por defecto, #29); --tope-s S es un seguro de tiempo, apagado
    --n-latencia N     piezas para medir la latencia (50 por defecto; con 50, p99 es casi el máximo)

`--humo` corre todo el flujo (carga, perfil, ajuste, calibración, prueba, latencia, semillas, elección,
gráficos y metadatos) con los dos tipos de MANTA que deciden, pero sin abrir su prueba sellada: 40 piezas
ajustan, 200 de «calibra» calibran y otras 60 de «calibra» hacen de prueba, con la mitad rotulada «mala» de
mentira. 20 pasos de Dinomaly y 5 piezas de latencia. No guarda la decisión.
"""

import dataclasses
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from comun import AZUL, NARANJA, RESULTADOS, TINTA2, barras_h, decidir, estilo, guardar
from matplotlib import pyplot as plt

from golillas import conjuntos
from golillas.datos import RAIZ
from golillas.decision import Estado, clase_aiag, estados, ic_exacto, retiradas, umbral_conformal
from golillas.estadistica import alfa_con_no_medidas
from golillas.metodos import EXPLICA, FAMILIA, METODOS, crear
from golillas.metodos.clasica import leer_perfil, perfil
from golillas.metricas import auc, auc_ic

try:  # lo escribe otro agente (golillas/corrida.py); sin él, un respaldo mínimo
    from golillas.corrida import guardar_json, metadatos
except ImportError:
    def metadatos(semilla=None, extra=None):
        import subprocess

        try:
            commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=RAIZ, capture_output=True, text=True,
                                    check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            commit = None
        return dict(fecha=time.strftime("%Y-%m-%dT%H:%M:%S"), commit=commit, comando=sys.argv, semilla=semilla,
                    torch=torch.__version__, **(extra or {}))

    def guardar_json(ruta_csv, meta):
        Path(ruta_csv).with_suffix(".meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False,
                                                                       default=str))


def opcion(nombre: str, defecto: str | None = None) -> str | None:
    """Valor de `--nombre x` o `--nombre=x` en la línea de comandos."""
    for i, a in enumerate(sys.argv):
        if a == nombre and i + 1 < len(sys.argv):
            return sys.argv[i + 1]
        if a.startswith(nombre + "="):
            return a.split("=", 1)[1]
    return defecto


HUMO = "--humo" in sys.argv
SUFIJO = opcion("--sufijo", "")
SUF = ("_humo" if HUMO else "") + SUFIJO
VISTAS = int(opcion("--vistas", "5"))
if VISTAS not in (1, 5):
    sys.exit("--vistas es 1 o 5")
SELECCION = tuple(opcion("--metodos").split(",")) if opcion("--metodos") else None
if SELECCION and (malos := [m for m in SELECCION if m not in METODOS]):
    sys.exit(f"métodos desconocidos: {malos}; los hay: {', '.join(METODOS)}")
SEMILLAS = tuple(int(x) for x in opcion("--semillas").split(",")) if opcion("--semillas") else ()
ALFA = 0.03
MS_MAX = 100.0
HILOS = 4  # hilos de PyTorch con los que se mide la latencia en CPU (la CPU del servidor tiene 4 núcleos)
DECIDEN = ("manta_red_washer", "manta_yellow_green_washer")
INFORMAN = ("roboflow_saksit_metal_washer", "roboflow_renuka_washer_defect", "roboflow_washer_classifier", "kaggle",
            "edge_impulse")
NOMBRE = {"manta_red_washer": "MANTA roja", "manta_yellow_green_washer": "MANTA amarillo-verde",
          "kaggle": "Kaggle", "edge_impulse": "Edge Impulse"}
N_HUMO, N_HUMO_CAL, N_HUMO_PR = 40, 200, 60  # con 200 que calibran α = 3 % tiene umbral (n + 1 > 1/α)
N_LATENCIA = 5 if HUMO else int(opcion("--n-latencia", "50"))
POCAS_N, POCAS_SEMILLAS = (1, 4, 16, 64), range(5)
SIN_ENTRENAMIENTO = [m for m in METODOS if FAMILIA[m] == "sin_entrenamiento"]
CON_AZAR = [m for m in METODOS if FAMILIA[m] in ("sin_entrenamiento", "con_entrenamiento")]  # los de --semillas
FASES = ("ajuste", "calibracion", "inferencia", "latencia")  # cada una con su propio error (#20)
# Opciones de los métodos de IA (e14 las importa): el humo baja los pasos de Dinomaly; sin tope de tiempo (#18)
_dino = {k: v for k, v in dict(pasos=20 if HUMO else None, tope_s=None).items() if v is not None}
if opcion("--pasos"):
    _dino["pasos"] = int(opcion("--pasos"))
if opcion("--tope-s"):
    _dino["tope_s"] = float(opcion("--tope-s"))
OPCIONES = {"dinomaly": _dino} if _dino else {}


def log(*a):
    print(*a, flush=True)


def cargar(conjunto, grupo, n=None):
    return conjuntos.cargar(conjunto, grupo, n=n)


def particion(conjunto):
    """(ajustan, calibran, prueba). El humo no abre la prueba sellada: la «prueba» son 60 de las que calibran."""
    if not HUMO:
        return cargar(conjunto, "ajusta"), cargar(conjunto, "calibra"), cargar(conjunto, "prueba")
    cal = cargar(conjunto, "calibra", N_HUMO_CAL + N_HUMO_PR)
    ca, pr = cal[:N_HUMO_CAL], cal[N_HUMO_CAL:]
    for p in pr[::2]:  # la mitad «mala» de mentira, solo para recorrer el código
        p.mala, p.defecto = True, "de_mentira"
    return cargar(conjunto, "ajusta", N_HUMO), ca, pr


def una_vista(piezas, vista):
    """La misma pieza con solo su vista de arriba (diseño factorial del #8); las de una sola vista quedan igual."""
    return [dataclasses.replace(p, vistas=[p.vistas[vista]]) if len(p.vistas) > 1 else p for p in piezas]


def opciones(nombre, semilla):
    o = dict(OPCIONES.get(nombre, {}))
    if FAMILIA[nombre] != "clasica":  # la clásica no tiene azar ni acepta semilla
        o["semilla"] = semilla
    return o


# ---------------------------------------------------------------- medidas
def tiempos_ms(f, piezas):
    for p in piezas[:3]:
        f(p)
    t = []
    for p in piezas:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        f(p)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t.append((time.perf_counter() - t0) * 1000)
    return t


def percentiles(t):
    """p50, p95, p99, máximo y media de los tiempos (ms): el plazo, no solo la mediana (#22)."""
    a = np.asarray(t, float)
    return dict(p50=float(np.percentile(a, 50)), p95=float(np.percentile(a, 95)), p99=float(np.percentile(a, 99)),
                max=float(a.max()), media=float(a.mean()), n=len(a))


def latencias(met, nombre, piezas):
    """Percentiles de ms por pieza: dict(cpu=…, gpu=… o None, error_gpu=…). CPU con 4 hilos, con las piezas que ajustan.

    Los hilos de PyTorch se restauran pase lo que pase (#20). La GPU solo informa: si se queda sin memoria
    (anomalydino pide ~2,8 GB por pieza en la GTX 1060, v7 y v8), se anota y se mide igual la CPU, que es la que
    decide (ADR 0017).
    """
    gpu = error_gpu = None
    if FAMILIA[nombre] != "clasica" and torch.cuda.is_available():
        try:
            gpu = percentiles(tiempos_ms(met.una_pieza, piezas))
        except torch.cuda.OutOfMemoryError as e:
            error_gpu = repr(e)[:200]
            gc.collect()
            torch.cuda.empty_cache()
    hilos = torch.get_num_threads()
    cpu = None
    try:
        torch.set_num_threads(HILOS)
        cpu = met.en_cpu() if hasattr(met, "en_cpu") else met
        t_cpu = percentiles(tiempos_ms(cpu.una_pieza, piezas))
    finally:
        torch.set_num_threads(hilos)
        del cpu
        gc.collect()
    return dict(cpu=t_cpu, gpu=gpu, error_gpu=error_gpu)


def columnas_latencia(lat):
    """Plazo (latencia p50, p95, p99, máx.) y capacidad TEÓRICA (piezas/s con N = 1 y 4, sin contención)."""
    c = dict.fromkeys(("ms_cpu", "ms_cpu_p95", "ms_cpu_p99", "ms_cpu_max", "ms_cpu_media", "ms_gpu", "ms_gpu_p95",
                       "ms_gpu_p99", "ms_gpu_max", "cap_teorica_n1_pzs_s", "cap_teorica_n4_pzs_s",
                       "piezas_min_cpu_teorica_serie", "error_latencia_gpu"), np.nan)
    c.update(n_latencia=0, hilos_latencia=HILOS)
    if not lat:
        return c
    if lat.get("error_gpu"):
        c["error_latencia_gpu"] = lat["error_gpu"]
    cpu = lat["cpu"]
    c.update(ms_cpu=cpu["p50"], ms_cpu_p95=cpu["p95"], ms_cpu_p99=cpu["p99"], ms_cpu_max=cpu["max"],
             ms_cpu_media=cpu["media"], n_latencia=cpu["n"])
    if cpu["media"] > 0:  # capacidad teórica en serie: N trabajadores independientes con la latencia media de 4 hilos
        c.update(cap_teorica_n1_pzs_s=1000 / cpu["media"], cap_teorica_n4_pzs_s=4000 / cpu["media"],
                 piezas_min_cpu_teorica_serie=60_000 / cpu["media"])
    if lat["gpu"]:
        g = lat["gpu"]
        c.update(ms_gpu=g["p50"], ms_gpu_p95=g["p95"], ms_gpu_p99=g["p99"], ms_gpu_max=g["max"])
    return c


SIN_UMBRAL = "sin umbral"  # clase_aiag de una fila sin umbral: no hay decisión que contar (#2)

TASAS = ("no_deteccion", "no_deteccion_lo", "no_deteccion_hi", "falsa_alarma", "falsa_alarma_lo", "falsa_alarma_hi",
         "sensibilidad", "especificidad", "precision", "f1", "efectividad")


def metricas(y, s, est):
    """Conteos y tasas con los estados de decisión (#2); el AUC usa los puntajes y no depende del umbral."""
    a_lo, a_hi = auc_ic(y, s)
    if any(e is Estado.SIN_UMBRAL for e in est):
        return dict(malas=np.nan, n_malas=int(y.sum()), falsas=np.nan, n_buenas=int((~y).sum()),
                    **dict.fromkeys(TASAS, np.nan), clase_aiag=SIN_UMBRAL, auc=auc(y, s), auc_lo=float(a_lo),
                    auc_hi=float(a_hi))
    retira = retiradas(est)
    tp, fn = int((retira & y).sum()), int((~retira & y).sum())
    fp, tn = int((retira & ~y).sum()), int((~retira & ~y).sum())
    nm, nb = tp + fn, fp + tn
    lo_nd, hi_nd = ic_exacto(fn, nm)
    lo_fa, hi_fa = ic_exacto(fp, nb)
    prec = tp / (tp + fp) if tp + fp else np.nan
    sens = tp / nm
    return dict(malas=tp, n_malas=nm, falsas=fp, n_buenas=nb, no_deteccion=fn / nm, no_deteccion_lo=lo_nd,
                no_deteccion_hi=hi_nd, falsa_alarma=fp / nb, falsa_alarma_lo=lo_fa, falsa_alarma_hi=hi_fa,
                sensibilidad=sens, especificidad=tn / nb, precision=prec,
                f1=2 * prec * sens / (prec + sens) if tp else 0.0, efectividad=(tp + tn) / (nm + nb),
                clase_aiag=clase_aiag(fn, nm, fp, nb), auc=auc(y, s), auc_lo=float(a_lo), auc_hi=float(a_hi))


# ---------------------------------------------------------------- un conjunto
def correr(nombre, per, aj, ca, pr, semilla, latencia):
    """Un método, fase por fase (#20). Devuelve dict(met, u, S, lat, errores={fase: repr}).

    Una fase que falla corta las siguientes, salvo la latencia: es la última y su fallo deja intactas las
    métricas de detección (el método queda con `ms_cpu` = NaN y `error_latencia`).
    """
    r = dict(met=None, u=np.nan, S=None, Sc=None, alfa=ALFA, no_medidas=0, lat=None, errores={})
    try:
        r["met"] = crear(nombre, per, **opciones(nombre, semilla))
        r["met"].ajustar(aj)
    except Exception as e:  # noqa: BLE001 — cada fase informa su error
        r["errores"]["ajuste"] = repr(e)[:400]
        return r
    try:
        r["Sc"] = r["met"].puntajes_vistas(ca)
        # α corregido por las buenas que calibran y no se pudieron medir (#7, ADR 0024), como en e14
        r["no_medidas"] = int((~np.isfinite(r["Sc"]).all(1)).sum())
        r["alfa"] = alfa_con_no_medidas(ALFA, r["no_medidas"], len(ca))
        r["u"] = umbral_conformal(r["Sc"].max(1), r["alfa"])
    except Exception as e:  # noqa: BLE001
        r["errores"]["calibracion"] = repr(e)[:400]
        return r
    try:
        r["S"] = r["met"].puntajes_vistas(pr)
    except Exception as e:  # noqa: BLE001
        r["errores"]["inferencia"] = repr(e)[:400]
        return r
    if latencia:
        try:
            r["lat"] = latencias(r["met"], nombre, aj[:N_LATENCIA])
        except Exception as e:  # noqa: BLE001
            r["errores"]["latencia"] = repr(e)[:400]
    return r


def liberar(r):
    r["met"] = None
    gc.collect()
    torch.cuda.empty_cache()


def estado_de(errores):
    """«ok» o el nombre de la primera fase que falló (error_ajuste, …, error_latencia)."""
    return next((f"error_{f}" for f in FASES if f in errores), "ok")


def fila_errores(errores):
    """Las cuatro columnas de error y la consolidada `error`, que solo cuenta las fases que invalidan la detección."""
    fatal = next((f for f in FASES[:3] if f in errores), None)
    return {**{f"error_{f}": errores.get(f, np.nan) for f in FASES}, "estado": estado_de(errores),
            "error": f"{fatal}: {errores[fatal]}" if fatal else np.nan}


def evaluar(conjunto, per=None, decide=True, metodos=None, semillas=()):
    """Ajusta, calibra y mide cada método en un conjunto.

    Devuelve las filas de resumen, por pieza, por defecto, por vista y por semilla. Con `semillas`, los métodos
    con entrenamiento o azar se repiten con cada semilla distinta de 0 (la 0 es la corrida principal); esas
    repeticiones solo informan y no miden latencia.
    """
    t0 = time.time()
    aj, ca, pr = particion(conjunto)
    per = per or (perfil(conjunto, aj) if HUMO else leer_perfil(conjunto))
    log(f"== {conjunto}: {len(aj)} ajustan, {len(ca)} calibran, prueba {sum(not p.mala for p in pr)} buenas y "
        f"{sum(p.mala for p in pr)} malas ({time.time() - t0:.0f} s de carga) · IA con {VISTAS} vista(s)")
    y = np.array([p.mala for p in pr])
    T, P, D, V, E = [], [], [], [], []
    for nombre in metodos or SELECCION or METODOS:
        fam = FAMILIA[nombre]
        base = dict(conjunto=conjunto, metodo=nombre, familia=fam, explica=EXPLICA[fam], decide=decide, vistas=VISTAS)
        if fam == "clasica" and not per["clasica_aplica"]:
            T.append({**base, "aplica": False})
            log(f"  {nombre}: no aplica (mide {per['mide']:.0%} de las que ajustan)")
            continue
        # la IA con 1 vista usa la vista de arriba de la clásica; la clásica elige su vista sola
        sola = VISTAS == 1 and fam != "clasica"
        a_, c_, p_ = (una_vista(x, per["vista_arriba"]) for x in (aj, ca, pr)) if sola else (aj, ca, pr)
        t1 = time.time()
        r = correr(nombre, per, a_, c_, p_, 0, bool(decide))
        fila_err = fila_errores(r["errores"])
        if any(f in r["errores"] for f in FASES[:3]):
            T.append({**base, "aplica": True, **fila_err})
            log(f"  {nombre}: {fila_err['estado'].upper()} {fila_err['error']}")
            liberar(r)
            continue
        met, u, S = r["met"], r["u"], r["S"]
        s, est = S.max(1), estados(S, u)
        retira = retiradas(est)
        sin_umbral = any(e is Estado.SIN_UMBRAL for e in est)
        info = dict(getattr(met, "info", {}), vistas=VISTAS, semilla=0)
        if fam == "clasica":
            info["sin_medir_ajusta"] = met.sin_medir
        lat = columnas_latencia(r["lat"])
        for p, fila in zip(c_, r["Sc"]):  # las que calibran, para fusionar detectores sin reentrenar (#14)
            CALIBRA.append(dict(conjunto=conjunto, metodo=nombre, pieza=p.id, s=float(np.max(fila)),
                                **{f"s_v{k}": float(v) for k, v in enumerate(fila)}))
        T.append({**base, "aplica": True, "umbral": u, "alfa_prima": r["alfa"], "no_medidas_calibra": r["no_medidas"],
                  **metricas(y, s, est), **lat, **fila_err,
                  "advertencia": info.get("advertencia", np.nan), "s_total": time.time() - t1,
                  "info": json.dumps(info, default=float)})
        for p, si, ri, fila in zip(pr, s, retira, S):
            P.append(dict(conjunto=conjunto, metodo=nombre, pieza=p.id, mala=p.mala, defecto=p.defecto, s=float(si),
                          umbral=u, retira=bool(ri), **{f"s_v{k}": float(v) for k, v in enumerate(fila)}))
        for d in sorted({p.defecto for p in pr if p.mala}):
            m = np.array([p.defecto == d for p in pr])
            D.append(dict(conjunto=conjunto, metodo=nombre, defecto=d, n=int(m.sum()),
                          detectadas=np.nan if sin_umbral else int(retira[m].sum())))
        if S.shape[1] > 1:
            V += [dict(conjunto=conjunto, metodo=nombre, vista=k, auc=auc(y, S[:, k])) for k in range(S.shape[1])]
        rr = T[-1]
        log(f"  {nombre}: malas {rr['malas']}/{rr['n_malas']}, falsas {rr['falsas']}/{rr['n_buenas']} "
            f"({rr['clase_aiag']}), AUC {rr['auc']:.3f}, {lat['ms_cpu']:.0f} ms CPU (p95 {lat['ms_cpu_p95']:.0f}), "
            f"{time.time() - t1:.0f} s" + (f" · {fila_err['estado']}" if fila_err["estado"] != "ok" else "")
            + (f" · ADVERTENCIA: {info['advertencia']}" if "advertencia" in info else ""))
        if nombre in CON_AZAR and semillas:
            if 0 in semillas:  # la corrida principal ya es la de la semilla 0
                E.append(dict(conjunto=conjunto, metodo=nombre, semilla=0, vistas=VISTAS, estado="ok",
                              **{k: rr[k] for k in ("malas", "n_malas", "falsas", "n_buenas", "sensibilidad",
                                                    "falsa_alarma", "auc", "umbral", "clase_aiag")}))
            liberar(r)
            for sem in (x for x in semillas if x != 0):
                t2 = time.time()
                r2 = correr(nombre, per, a_, c_, p_, sem, False)
                fe = fila_errores(r2["errores"])
                fila = dict(conjunto=conjunto, metodo=nombre, semilla=sem, vistas=VISTAS, **fe)
                if r2["S"] is not None:
                    est2 = estados(r2["S"], r2["u"])
                    m2 = metricas(y, r2["S"].max(1), est2)
                    fila |= dict(umbral=r2["u"], **{k: m2[k] for k in ("malas", "n_malas", "falsas", "n_buenas",
                                                                       "sensibilidad", "falsa_alarma", "auc",
                                                                       "clase_aiag")})
                E.append(fila)
                log(f"  {nombre} semilla {sem}: malas {fila.get('malas')}/{fila.get('n_malas')}, falsas "
                    f"{fila.get('falsas')}/{fila.get('n_buenas')}, AUC {fila.get('auc', float('nan')):.3f}, "
                    f"{time.time() - t2:.0f} s" + (f" · {fe['estado']}" if fe["estado"] != "ok" else ""))
                liberar(r2)
        liberar(r)
    return T, P, D, V, E


def resumen_semillas(E):
    """Por conjunto y método: media y rango (mín., máx.) de sensibilidad, falsa alarma y AUC entre semillas."""
    E = pd.DataFrame(E)
    if E.empty or "sensibilidad" not in E:
        return pd.DataFrame()
    g = E[E.estado == "ok"].groupby(["conjunto", "metodo"], sort=False)
    cols = {f"{c}_{f}": (c, f) for c in ("sensibilidad", "falsa_alarma", "auc") for f in ("mean", "min", "max")}
    out = g.agg(n_semillas=("semilla", "nunique"), **cols).reset_index()
    return out.rename(columns={c: c.replace("_mean", "_media") for c in out.columns})


# ---------------------------------------------------------------- criterio
def elegir(T):
    """Devuelve (tabla por método, elegido o None)."""
    filas = []
    for m, g in T[T.conjunto.isin(DECIDEN)].groupby("metodo", sort=False):
        ok = [bool(r.aplica and pd.isna(getattr(r, "error", np.nan)) and r.clase_aiag == "aceptable"
                   and r.ms_cpu <= MS_MAX)
              for r in g.itertuples()]
        filas.append(dict(metodo=m, familia=FAMILIA[m], explica=EXPLICA[FAMILIA[m]],
                          cumple=bool(len(g) == len(DECIDEN) and all(ok)),
                          det_media=float(g.sensibilidad.mean()), ms_media=float(g.ms_cpu.mean()),
                          ms_p95_media=float(g.ms_cpu_p95.mean()) if "ms_cpu_p95" in g else np.nan))
    M = pd.DataFrame(filas).set_index("metodo")
    c = M[M.cumple]
    if c.empty:
        return M, None
    emp = c[c.det_media >= c.det_media.max() - 0.02]
    return M, emp.sort_values(["explica", "ms_media"]).index[0]


CALIBRA: list[dict] = []  # puntajes de las que calibran, por método (se guardan como e13_<nombre>_calibra)


def guardar_tablas(nombre, T, P, D, V, E=None):
    for sufijo, filas in (("", T), ("_puntajes", P), ("_por_defecto", D), ("_por_vista", V), ("_calibra", CALIBRA)):
        pd.DataFrame(filas).to_csv(RESULTADOS / f"e13_{nombre}{sufijo}{SUF}.csv", index=False)
    if E:
        pd.DataFrame(E).to_csv(RESULTADOS / f"e13_semillas{SUF}.csv", index=False)
        resumen_semillas(E).to_csv(RESULTADOS / f"e13_semillas_resumen{SUF}.csv", index=False)


def corrida():
    import anomalib

    salida = RESULTADOS / f"e13_metodos{SUF}.csv"
    if salida.exists() and not HUMO:
        sys.exit(f"{salida.name} ya existe: la corrida única no pisa resultados. Usa --sufijo _v8 (o el que toque)")
    t0 = time.time()
    log(f"e13 {'HUMO' if HUMO else ''} · torch {torch.__version__} · anomalib {anomalib.__version__} · "
        f"{torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'} · {VISTAS} vista(s)")
    T, P, D, V, E = [], [], [], [], []
    for c in DECIDEN:
        t, p, d, v, e = evaluar(c, decide=True, semillas=SEMILLAS)
        T, P, D, V, E = T + t, P + p, D + d, V + v, E + e
        guardar_tablas("metodos", T, P, D, V, E)  # se guarda tras cada tipo por si la corrida se corta
    T = pd.DataFrame(T)
    M, elegido = elegir(T)
    M.to_csv(RESULTADOS / f"e13_eleccion{SUF}.csv")
    parcial = SELECCION is not None
    info = dict(elegido=elegido, ninguno_cumple=elegido is None, adoptado=elegido is not None, alfa=ALFA,
                deciden=list(DECIDEN), ms_max=MS_MAX, minutos=round((time.time() - t0) / 60, 1), vistas=VISTAS,
                parcial=parcial, humo=HUMO, semillas=list(SEMILLAS),
                dispositivo=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")
    (RESULTADOS / f"e13_eleccion{SUF}.json").write_text(json.dumps(info, indent=1, ensure_ascii=False))
    guardar_json(salida, metadatos(semilla=0, extra=dict(info, metodos=list(SELECCION or METODOS), sufijo=SUFIJO,
                                                         opciones=OPCIONES, n_latencia=N_LATENCIA)))
    log(M.round(3).to_string())
    log(f"elegido: {elegido or 'ninguno cumple'} · {info['minutos']} min" + (" · PARCIAL" if parcial else ""))
    if not HUMO and not parcial:
        detalle = {f"{NOMBRE[r.conjunto]}·{r.metodo}": (f"{r.malas}/{r.n_malas} malas, {r.falsas}/{r.n_buenas} falsas, "
                                                         f"{r.clase_aiag}, {r.ms_cpu:.0f} ms")
                   for r in T.itertuples() if r.aplica and pd.isna(getattr(r, "error", np.nan))}
        decidir(f"enfoque_v5{SUFIJO}", elegido or "ninguno",
                "ADR 0017: en cada golilla de MANTA, no detección ≤ 2 % y falsas ≤ 5 % (AIAG aceptable) con umbral "
                "conformal α' (α = 3 % corregido por las no medidas, ADR 0029), y ≤ 100 ms por pieza en la CPU del "
                "servidor; gana la mayor detección media; "
                "empate ≤ 2 puntos → clásica, sin entrenamiento, con entrenamiento, texto; después, la más rápida",
                experimento="e13", adoptado=elegido is not None, ninguno_cumple=elegido is None, detalle=detalle,
                vistas=VISTAS)
    return T


# ---------------------------------------------------------------- después de decidir
def informa():
    T, P, D, V = [], [], [], []
    for c in INFORMAN:
        t, p, d, v, _ = evaluar(c, leer_perfil(c), decide=False)
        T, P, D, V = T + t, P + p, D + d, V + v
        guardar_tablas("informa", T, P, D, V)


def pocas():
    """AUC con 1, 4, 16 y 64 piezas que ajustan (5 semillas), y WinCLIP sin ninguna."""
    F = []
    for c in DECIDEN:
        aj, pr = cargar(c, "ajusta"), cargar(c, "prueba")
        y = np.array([p.mala for p in pr])
        met = crear("winclip").ajustar(aj[:1])
        F.append(dict(conjunto=c, metodo="winclip", n=0, semilla=0, auc=auc(y, met.puntajes_vistas(pr).max(1))))
        for m in SIN_ENTRENAMIENTO:
            for n in POCAS_N:
                for sem in POCAS_SEMILLAS:
                    met = crear(m, leer_perfil(c), semilla=sem).ajustar(conjuntos.submuestra(aj, n, sem))
                    F.append(dict(conjunto=c, metodo=m, n=n, semilla=sem, auc=auc(y, met.puntajes_vistas(pr).max(1))))
                    del met
                    torch.cuda.empty_cache()
                log(c, m, n, np.mean([f["auc"] for f in F if f["metodo"] == m and f["n"] == n and f["conjunto"] == c]))
            pd.DataFrame(F).to_csv(RESULTADOS / "e13_pocas.csv", index=False)


# ---------------------------------------------------------------- control contra e12
def control():
    """Con la configuración de e12 (recortes de e11, partición de e12), el PatchCore propio repite e12 en Kaggle."""
    from golillas.metodos.patchcore_propio import CAPAS, PatchCore

    R = pd.read_csv(RESULTADOS / "e11_rasgos.csv")
    X = torch.load(RAIZ / "cache" / "e11_recortes.pt", weights_only=True)["X"]["fijo"]  # #34: solo tensores y números
    P = pd.read_csv(RESULTADOS / "e12_particion.csv")
    papel = dict(zip(P[P.montaje == "kaggle"].id, P[P.montaje == "kaggle"].papel))
    kg = (R.montaje == "kaggle").values
    cal = kg & (R.grupo == "calibracion").values
    idx = {q: np.where(cal & (R.id.map(papel) == q).values)[0] for q in ("ajusta", "calibra")}
    med = np.where(kg & (R.grupo == "medicion").values)[0]

    def sel(i):
        return X[torch.as_tensor(i, dtype=torch.long)]

    pc = PatchCore(CAPAS["l2+l3"], 0.01).ajustar(sel(idx["ajusta"]), giros=1)
    u = umbral_conformal(pc.puntaje(sel(idx["calibra"])), ALFA)
    s, y = pc.puntaje(sel(med)), R.mala.values[med].astype(bool)
    E = pd.read_csv(RESULTADOS / "e12_candidatos.csv", index_col=0).loc["patchcore_l2+l3_fijo"]
    retira = retiradas(estados(s, u))
    r = dict(e13=dict(malas=int(retira[y].sum()), falsas=int(retira[~y].sum())),
             e12=dict(malas=int(E.kaggle_malas), falsas=int(E.kaggle_falsas)),
             n=dict(ajusta=len(idx["ajusta"]), calibra=len(idx["calibra"]), mide=len(med)))
    r["igual"] = r["e13"] == r["e12"]
    (RESULTADOS / "e13_control.json").write_text(json.dumps(r, indent=1))
    log("control contra e12 (PatchCore propio l2+l3 fijo, Kaggle):", r)
    if not r["igual"]:
        sys.exit("el control NO repite e12: revisar antes de seguir")


# ---------------------------------------------------------------- gráficos
def figuras():
    T = pd.read_csv(RESULTADOS / f"e13_metodos{SUF}.csv")
    info = json.loads((RESULTADOS / f"e13_eleccion{SUF}.json").read_text())
    T = T[T.aplica & T.get("error", pd.Series(np.nan, index=T.index)).isna()]
    orden = [m for m in METODOS if m in set(T.metodo)]
    tab = {c: T[T.conjunto == c].set_index("metodo").reindex(orden) for c in DECIDEN}
    colores = [AZUL, NARANJA]
    fig, axs = plt.subplots(1, 3, figsize=(17, 6), sharey=True)
    barras_h(axs[0], orden, [100 * tab[c].sensibilidad for c in DECIDEN], [NOMBRE[c] for c in DECIDEN],
             colores=colores, elegido=info["elegido"], fmt="{:.0f}", lim=(0, 118))
    axs[0].axvline(98, color=TINTA2, lw=0.8, ls=":")
    axs[0].set_title("Malas detectadas (%) · línea: 98 % (AIAG)", fontsize=10)
    barras_h(axs[1], orden, [100 * tab[c].falsa_alarma for c in DECIDEN], [NOMBRE[c] for c in DECIDEN],
             colores=colores, elegido=info["elegido"], fmt="{:.1f}", leyenda=False)
    axs[1].axvline(5, color=TINTA2, lw=0.8, ls=":")
    axs[1].set_title("Buenas retiradas por error (%) · línea: 5 % (AIAG)", fontsize=10)
    barras_h(axs[2], orden, [tab[c].ms_cpu for c in DECIDEN], [NOMBRE[c] for c in DECIDEN], colores=colores,
             elegido=info["elegido"], fmt="{:.0f}", leyenda=False)
    axs[2].set_xscale("log")
    axs[2].axvline(MS_MAX, color=TINTA2, lw=0.8, ls=":")
    axs[2].set_title("ms por pieza en la CPU (mediana) · línea: 100 ms", fontsize=10)
    estrella = "★ = elegido" if info["elegido"] else "ninguno cumple: no se adopta nada"
    vistas = f" · IA con {info['vistas']} vista(s)" if info.get("vistas", 5) != 5 else ""
    if "alfa_prima" in T:  # desde la v8 el umbral usa α' (α = 3 % corregido por las no medidas)
        rango = sorted({f"{100 * x:.1f}".replace(".", ",") for x in T.alfa_prima.dropna()})
        valor = " a ".join(dict.fromkeys([rango[0], rango[-1]])) if rango else "?"
        umbral = f"α' = {valor} % (α = 3 % corregido, ADR 0029)"
    else:
        umbral = "α = 3 % (ADR 0017)"
    fig.suptitle(f"e13{SUF}: clásica contra IA, umbral conformal {umbral}{vistas} · {estrella}", x=0.01,
                 ha="left", fontsize=12, y=1.02)
    guardar(fig, f"e13_estado_del_arte{SUF}.png")


def main():
    estilo()
    if "--perfil" in sys.argv:
        for c in (*DECIDEN, *INFORMAN):
            p = perfil(c, conjuntos.cargar(c, "ajusta"), guardar=True)
            log(c, {k: p[k] for k in ("vista_arriba", "invertir", "escala", "mide", "clasica_aplica")})
    elif "--control" in sys.argv:
        control()
    elif "--informa" in sys.argv:
        informa()
    elif "--pocas" in sys.argv:
        pocas()
    elif "--figuras" in sys.argv:
        figuras()
    else:
        corrida()
        figuras()


if __name__ == "__main__":
    main()
