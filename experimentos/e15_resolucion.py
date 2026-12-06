"""e15, parte B (ADR 0026, exploratorio): la tableta roja a la resolución de origen.

- AnomalyDINO con la vista sin reducir (~354 px) y su pre-procesador a 350 × 350 (múltiplo de 14).
- Dinomaly con la vista sin reducir, 448 × 448 y SIN recorte central, 5.000 pasos, semilla 0.
Todo lo demás como en e14: las mismas 289 que ajustan, las mismas 1.000 que calibran, α' corregido por
las no medidas y `golillas.decision.estados`. Se compara la detección de protrusiones con la fila del
mismo método en e14 (regla del ADR 0026, fijada antes de correr). La prueba ya se abrió en e14: esto no
demuestra nada, solo explica.

Uso: python experimentos/e15_observabilidad.py --resolucion [--metodos anomalydino,dinomaly] [--humo]
"""

from __future__ import annotations

import gc
import json
import sys
import time

import numpy as np
import pandas as pd
import torch
from e13_estado_del_arte import log, metricas

from golillas import conjuntos, sello
from golillas.datos import RESULTADOS
from golillas.decision import estados, retiradas, umbral_conformal
from golillas.estadistica import alfa_con_no_medidas, cota_superior
from golillas.metodos.ia import MODELOS, Anomalib, sembrar

C = sello.TABLETA
ALFA, BLOQUE = 0.03, 200
HUMO = "--humo" in sys.argv
SUF = "_humo" if HUMO else ""
# método: (lado de la entrada, recorte) — ADR 0026, parte B
CONFIG = {"anomalydino": (350, None), "dinomaly": (448, 448)}


class Origen(Anomalib):
    """Un método de anomalib con otro tamaño de entrada (y sin recorte), lo demás por defecto."""

    def __init__(self, nombre, lado, recorte, **kw):
        self.lado, self.recorte = lado, recorte
        super().__init__(nombre, **kw)

    def _nuevo(self):
        import anomalib.models as am

        sembrar(self.semilla)
        cls = getattr(am, MODELOS[self.nombre])
        if self.nombre == "dinomaly":
            pre = cls.configure_pre_processor(image_size=(self.lado, self.lado), crop_size=self.recorte)
        else:
            pre = cls.configure_pre_processor(image_size=(self.lado, self.lado))
        return cls(pre_processor=pre, post_processor=False, evaluator=False, visualizer=False)


def quintos(img):
    w = img.shape[1] // conjuntos.VISTAS_MANTA
    return [img[:, k * w : (k + 1) * w].copy() for k in range(conjuntos.VISTAS_MANTA)]


def piezas(fs, grupo):
    return [conjuntos.Pieza(r["pieza"], quintos(conjuntos.leer(r["ruta"], reducir=False)), r["clase"] == "mala",
                            r["defecto"], grupo) for r in fs]


def puntuar(met, fs, grupo):
    S = []
    for i in range(0, len(fs), BLOQUE):
        S.append(met.puntajes_vistas(piezas(fs[i : i + BLOQUE], grupo)))
        gc.collect()
    return np.vstack(S)


def base_e14(nombre):
    d = pd.read_csv(RESULTADOS / "tableta_roja_por_defecto.csv")
    r = d[(d.metodo == nombre) & (d.defecto == "protrusion")].iloc[0]
    return int(r.detectadas), int(r.n)


def lectura(det, n, det0, n0):
    p, p0 = det / n, det0 / n0
    if p > 2 * p0 and p - p0 >= 0.10:
        return "explica"
    if p - p0 < 0.05:
        return "no explica"
    return "sin decidir"


def resolucion():
    metodos = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--metodos=")), "anomalydino,dinomaly")
    salida = RESULTADOS / f"e15_resolucion{SUF}.json"
    if not HUMO and salida.exists():
        sys.exit("e15 --resolucion ya corrió: no se repite (ADR 0026)")
    aj, ca, pr = (sello.cargar(C, g, sello.TABLETA_RAIZ) for g in ("ajusta", "calibra", "prueba"))
    if HUMO:
        aj, pr, ca = aj[:20], [dict(r) for r in ca[100:140]], ca[:100]
        for r in pr[::2]:
            r["clase"], r["defecto"] = "mala", "protrusion"
    y = np.array([r["clase"] == "mala" for r in pr])
    log(f"e15 B {'HUMO' if HUMO else ''} · {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}"
        f" · {len(aj)} ajustan, {len(ca)} calibran, prueba {int((~y).sum())} buenas y {int(y.sum())} malas")
    piezas_aj = piezas(aj, "ajusta")
    T, P, D, C_, R = [], [], [], [], {}
    for nombre in metodos.split(","):
        lado, rec = CONFIG[nombre]
        t1 = time.time()
        opc = dict(pasos=20) if HUMO and nombre == "dinomaly" else {}
        # regla del ADR 0017, como en e14: si no cabe en memoria (aquí, al puntuar contra el banco), se ajusta
        # con una submuestra de las que ajustan (semilla 0) que baja a la mitad hasta que quepa
        n_aj = len(aj)
        while True:
            met = Origen(nombre, lado, rec, tope_s=float("inf"), **opc)
            try:
                met.ajustar(piezas_aj if n_aj == len(aj) else conjuntos.submuestra(piezas_aj, n_aj, 0))
                Sc = puntuar(met, ca, "calibra")
                break
            except torch.OutOfMemoryError:
                if nombre == "dinomaly" or n_aj <= 8:
                    raise
                del met
                gc.collect()
                torch.cuda.empty_cache()
                n_aj //= 2
                log(f"  {nombre}: sin memoria al puntuar; se ajusta con {n_aj} de {len(aj)} (ADR 0017)")
        met.info["ajustan_usadas"] = n_aj
        no_med = int((~np.isfinite(Sc).all(1)).sum())
        alfa = alfa_con_no_medidas(ALFA, no_med, len(ca))
        u = umbral_conformal(Sc.max(1), alfa)
        S = puntuar(met, pr, "prueba")
        s, est = S.max(1), estados(S, u)
        retira = retiradas(est)
        perdidas, falsas = int((~retira & y).sum()), int((retira & ~y).sum())
        fila = dict(metodo=nombre, lado=lado, recorte=rec or "ninguno", no_medidas_calibra=no_med, alfa_prima=alfa,
                    umbral=u, perdidas=perdidas, cota_no_deteccion=cota_superior(perdidas, int(y.sum())),
                    retiradas_buenas=falsas, cota_falso_rechazo=cota_superior(falsas, int((~y).sum())),
                    **metricas(y, s, est), s_total=time.time() - t1, info=json.dumps(met.info, default=float))
        T.append(fila)
        for r, fv in zip(ca, Sc):  # las que calibran, para fusionar detectores después (#14) sin reentrenar
            C_.append(dict(metodo=nombre, pieza=r["pieza"], s=float(np.max(fv)),
                           **{f"s_v{k}": float(v) for k, v in enumerate(fv)}))
        for r, si, ri, fv in zip(pr, s, retira, S):
            P.append(dict(metodo=nombre, pieza=r["pieza"], mala=r["clase"] == "mala", defecto=r["defecto"],
                          s=float(si), umbral=u, retira=bool(ri), **{f"s_v{k}": float(v) for k, v in enumerate(fv)}))
        for d in sorted({r["defecto"] for r in pr if r["clase"] == "mala"}):
            mk = np.array([r["defecto"] == d for r in pr])
            D.append(dict(metodo=nombre, defecto=d, n=int(mk.sum()), detectadas=int(retira[mk].sum())))
        mk = np.array([r["defecto"] == "protrusion" for r in pr])
        det, n = int(retira[mk].sum()), int(mk.sum())
        det0, n0 = base_e14(nombre)
        R[nombre] = dict(protrusion_detectadas=det, n=n, e14_detectadas=det0, e14_n=n0,
                         lectura=lectura(det, n, det0, n0) if not HUMO else "humo")
        log(f"  {nombre} ({lado} px, recorte {rec or 'ninguno'}): protrusión {det}/{n} (e14: {det0}/{n0}) → "
            f"{R[nombre]['lectura']}; pierde {perdidas}/{int(y.sum())}, retira {falsas}/{int((~y).sum())}, "
            f"{time.time() - t1:.0f} s")
        for nom, f in (("metodos", T), ("puntajes", P), ("por_defecto", D), ("calibra", C_)):
            pd.DataFrame(f).to_csv(RESULTADOS / f"e15_resolucion_{nom}{SUF}.csv", index=False)
        del met
        gc.collect()
        torch.cuda.empty_cache()
    salida.write_text(json.dumps(R, indent=1, ensure_ascii=False))
