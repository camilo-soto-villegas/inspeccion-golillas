"""e14: la prueba de la guía con la tableta roja de MANTA (ADR 0024, sección 4, pre-registrada).

Qué hace, por método de e13 (configuración por defecto, sin ajustar nada a la tableta):
1. Ajusta con las 289 buenas que ajustan (data/sellos/manta_red_tablet/ajusta.csv).
2. Puntúa las 1.000 que calibran y cuenta las no medidas (algún puntaje no finito). El umbral es el
   conformal partido con α' = alfa_con_no_medidas(0,03, no medidas, 1.000), el α = 3 % de e13
   corregido por las no medidas (#7). Decide `golillas.decision.estados`.
3. Puntúa la prueba sellada UNA sola vez: 1.186 buenas y 586 malas.
4. Regla fijada antes de abrir la prueba: no detección < 2 % demostrada si pierde 5 malas o menos
   de 586; falso rechazo ≤ 5 % si retira 46 buenas o menos de 1.186 (con las no evaluables);
   «aceptable» del AIAG demostrado si cumple las dos.
5. S5 (solo informa): las malas, en orden de su SHA-256, pasan por el SPRT calibrado del requisito
   (p₀ = 0,5 %, p₁ = 2 %, a = 4,48, b = −5,18, tope en 523 con c = 5), y se compara con la prueba
   fija (523, 5) sobre las primeras 523 malas del mismo orden.

Cada vista entra a 256 × 256 (INTER_AREA), el tamaño de la MANTA Tiny (golillas.conjuntos).
Las piezas se decodifican por bloques: 1.000 piezas con 5 vistas no caben juntas en 8 GB.

Uso (en norea-node, entorno golillas-sota-venv; mirar `nvidia-smi` antes):
    python experimentos/e14_tableta_roja.py --perfil   # perfil de la clásica, solo con las que ajustan
    python experimentos/e14_tableta_roja.py --humo     # humo SIN la prueba: 40 ajustan, 200 calibran y 60
                                                       # que calibran hacen de prueba; la mitad se rotula
                                                       # «mala» de mentira, solo para recorrer el código
    python experimentos/e14_tableta_roja.py            # la corrida única; se niega a correr dos veces
    python experimentos/e14_tableta_roja.py --figuras  # rehace docs/figuras/tableta_roja.png con lo guardado
    python experimentos/e14_tableta_roja.py --dinomaly-completo
        # DESPUÉS de la corrida única y solo INFORMA (pedido de Camilo, 30 nov): Dinomaly con sus 5.000
        # pasos, sin el corte de 2 h, para ver si el corte importó. No cambia el resultado pre-registrado.
Escribe resultados/tableta_roja_{metodos,puntajes,por_defecto}.csv y tableta_roja.json (_humo en el humo).
"""

import gc
import json
import sys
import time

import numpy as np
import pandas as pd
import torch
from e13_estado_del_arte import OPCIONES, SIN_UMBRAL, log, metricas

from golillas import conjuntos, sello
from golillas.datos import RESULTADOS
from golillas.decision import Estado, estados, retiradas, umbral_conformal
from golillas.estadistica import SPRT, alfa_con_no_medidas, calibrar_sprt, cota_superior, falso_rechazo
from golillas.metodos import EXPLICA, FAMILIA, METODOS, crear
from golillas.metodos.clasica import leer_perfil, perfil

HUMO = "--humo" in sys.argv
COMPLETO = "--dinomaly-completo" in sys.argv
SUF = "_humo" if HUMO else "_dinomaly_completo" if COMPLETO else ""
C = sello.TABLETA
ALFA = 0.03
BLOQUE = 200  # piezas decodificadas a la vez
MAX_PERDIDAS, MAX_RETIRADAS = 5, 46  # ADR 0024, sección 4: de 586 malas y de 1.186 buenas
N_MALAS, N_BUENAS = 586, 1186
P0, P1, A, B, N_FIJA, C_FIJA = 0.005, 0.02, 4.48, -5.18, 523, 5
N_HUMO, N_HUMO_CAL, N_HUMO_PR = 40, 200, 60  # con 200 que calibran α' > 1/(n + 1): hay umbral


def filas(grupo, n=None, semilla=0):
    return conjuntos.submuestra(sello.cargar(C, grupo, sello.TABLETA_RAIZ), n, semilla)


def puntuar(met, fs, grupo):
    """Puntajes por vista (piezas × vistas), decodificando por bloques."""
    S = []
    for i in range(0, len(fs), BLOQUE):
        S.append(met.puntajes_vistas(conjuntos.piezas_de(C, fs[i : i + BLOQUE], grupo)))
        gc.collect()
    return np.vstack(S)


def sprt_pre_registrado():
    """El SPRT del requisito, recalculado y comparado con los límites del ADR (si no calzan, se para)."""
    s = calibrar_sprt(P0, P1)
    if (round(s.a, 2), round(s.b, 2), s.n_max, s.c_max) != (A, B, N_FIJA, C_FIJA):
        sys.exit(f"el SPRT calibrado ({s.a:.2f}, {s.b:.2f}, {s.n_max}, {s.c_max}) no es el del ADR 0024")
    return SPRT(P0, P1, A, B, N_FIJA, C_FIJA)


def figuras():
    """Tres paneles: malas detectadas (protrusión y el resto), y las dos cotas contra su requisito."""
    from comun import AZUL, NARANJA, TINTA2, barras_h, estilo, guardar
    from matplotlib import pyplot as plt

    estilo()
    T = pd.read_csv(RESULTADOS / "tableta_roja_metodos.csv")
    T = T[T.aplica & T.perdidas.notna()].set_index("metodo")
    D = pd.read_csv(RESULTADOS / "tableta_roja_por_defecto.csv")
    pro = D[D.defecto == "protrusion"].set_index("metodo")
    resto = D[D.defecto != "protrusion"].groupby("metodo")[["detectadas", "n"]].sum()
    orden = list(T.index)
    fig, axs = plt.subplots(1, 3, figsize=(17, 5.5), sharey=True)
    barras_h(axs[0], orden,
             [100 * pro.detectadas[orden] / pro.n[orden], 100 * resto.detectadas[orden] / resto.n[orden]],
             [f"protrusión ({int(pro.n.iloc[0])})", f"los otros 5 defectos ({int(resto.n.iloc[0])})"],
             colores=[NARANJA, AZUL], fmt="{:.0f}", lim=(0, 115))
    axs[0].set_title("Malas detectadas (%)", fontsize=10)
    barras_h(axs[1], orden, [100 * T.cota_no_deteccion[orden]], fmt="{:.0f}", lim=(0, 115))
    axs[1].axvline(2, color=TINTA2, lw=0.8, ls=":")
    axs[1].set_title("No detección: cota unilateral 95 % (%) · línea: 2 %", fontsize=10)
    barras_h(axs[2], orden, [100 * T.cota_falso_rechazo[orden]], colores=[AZUL], fmt="{:.1f}", lim=(0, 6.5))
    axs[2].axvline(5, color=TINTA2, lw=0.8, ls=":")
    axs[2].set_title("Falso rechazo: cota unilateral 95 % (%) · línea: 5 %", fontsize=10)
    fig.suptitle("Tableta roja de MANTA, prueba sellada (586 malas, 1.186 buenas): el falso rechazo ≤ 5 % se demuestra "
                 "en los 6 métodos; la no detección < 2 %, en ninguno", x=0.01, ha="left", fontsize=12, y=1.03)
    guardar(fig, "tableta_roja.png")


def main():
    if "--figuras" in sys.argv:
        figuras()
        return
    if "--perfil" in sys.argv:
        p = perfil(C, conjuntos.piezas_de(C, filas("ajusta"), "ajusta"), guardar=True)
        log(C, {k: p[k] for k in ("vista_arriba", "invertir", "escala", "mide", "clasica_aplica")})
        return
    salida = RESULTADOS / f"tableta_roja{SUF}.json"
    if COMPLETO and not (RESULTADOS / "tableta_roja.json").exists():
        sys.exit("--dinomaly-completo solo informa: va después de que termine la corrida única")
    if not HUMO and (salida.exists() or (not COMPLETO and (RESULTADOS / "tableta_roja_metodos.csv").exists())):
        sys.exit("la prueba de la tableta roja ya se corrió: el pre-registro no deja repetirla (ADR 0024)")
    import anomalib

    t0 = time.time()
    disp = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    modo = "HUMO" if HUMO else "DINOMALY COMPLETO (informa)" if COMPLETO else "CORRIDA ÚNICA"
    log(f"e14 {modo} · torch {torch.__version__} · "
        f"anomalib {anomalib.__version__} · {disp}")
    sprt = sprt_pre_registrado()
    if HUMO:
        aj = filas("ajusta", N_HUMO)
        cal2 = filas("calibra", N_HUMO_CAL + N_HUMO_PR)
        ca, pr = cal2[:N_HUMO_CAL], [dict(r) for r in cal2[N_HUMO_CAL:]]  # la prueba sellada no se toca
        for r in pr[::2]:
            r["clase"], r["defecto"] = "mala", "de_mentira"
        per = perfil(C, conjuntos.piezas_de(C, aj, "ajusta"))
    else:
        aj, ca, pr = filas("ajusta"), filas("calibra"), filas("prueba")
        per = leer_perfil(C)
        n_b, n_m = sum(r["clase"] == "buena" for r in pr), sum(r["clase"] == "mala" for r in pr)
        if (len(aj), len(ca), n_b, n_m) != (289, 1000, N_BUENAS, N_MALAS):
            sys.exit(f"conteos distintos al pre-registro: {len(aj)}, {len(ca)}, {n_b}, {n_m}")
    piezas_aj = conjuntos.piezas_de(C, aj, "ajusta")
    y = np.array([r["clase"] == "mala" for r in pr])
    sha = np.array([r["sha256"] for r in pr])
    orden_malas = [i for i in np.argsort(sha, kind="stable") if y[i]]  # malas en orden de su SHA-256
    log(f"== {C}: {len(aj)} ajustan, {len(ca)} calibran, prueba {int((~y).sum())} buenas y {int(y.sum())} malas")

    T, P, D = [], [], []
    metodos = ("dinomaly",) if COMPLETO else METODOS
    opciones = {"dinomaly": dict(tope_s=float("inf"))} if COMPLETO else OPCIONES
    for nombre in metodos:
        fam = FAMILIA[nombre]
        base = dict(conjunto=C, metodo=nombre, familia=fam, explica=EXPLICA[fam])
        if fam == "clasica" and not per["clasica_aplica"]:
            T.append({**base, "aplica": False, "cumple": False})
            log(f"  {nombre}: no aplica (mide {per['mide']:.0%} de las que ajustan)")
            continue
        t1 = time.time()
        try:
            met = crear(nombre, per, **opciones.get(nombre, {}))
            met.ajustar(piezas_aj)
            Sc = puntuar(met, ca, "calibra")
            no_med = int((~np.isfinite(Sc).all(1)).sum())
            alfa = alfa_con_no_medidas(ALFA, no_med, len(ca))
            u = umbral_conformal(Sc.max(1), alfa)
            S = puntuar(met, pr, "prueba")
        except Exception as e:  # noqa: BLE001 — un método que falla se informa y no cumple
            T.append({**base, "aplica": True, "cumple": False, "error": repr(e)[:400]})
            log(f"  {nombre}: ERROR {e!r}")
            met = None
            gc.collect()
            torch.cuda.empty_cache()
            pd.DataFrame(T).to_csv(RESULTADOS / f"tableta_roja_metodos{SUF}.csv", index=False)
            continue
        s, est = S.max(1), estados(S, u)
        retira = retiradas(est)
        sin_umbral = any(e is Estado.SIN_UMBRAL for e in est)
        m = metricas(y, s, est)
        fila = {**base, "aplica": True, "no_medidas_calibra": no_med, "alfa_prima": alfa, "umbral": u, **m}
        if not sin_umbral:
            perdidas, falsas = int((~retira & y).sum()), int((retira & ~y).sum())
            fr = falso_rechazo(est[~y])
            seq = [not retira[i] for i in orden_malas]
            dec, n_dec, d_dec = sprt.recorrer(seq)
            perd_fija = int(sum(seq[:N_FIJA]))
            fila |= dict(perdidas=perdidas, cota_no_deteccion=cota_superior(perdidas, int(y.sum())),
                         retiradas_buenas=falsas, cota_falso_rechazo=cota_superior(falsas, int((~y).sum())),
                         no_evaluables_buenas=fr["no_evaluables"], retiradas_por_decision=fr["retiradas_por_decision"],
                         cumple_no_deteccion=perdidas <= MAX_PERDIDAS, cumple_falso_rechazo=falsas <= MAX_RETIRADAS,
                         sprt_decision=dec, sprt_malas=n_dec, sprt_perdidas=d_dec,
                         fija_perdidas=perd_fija, fija_decision="acepta" if perd_fija <= C_FIJA else "rechaza")
            fila["cumple"] = bool(fila["cumple_no_deteccion"] and fila["cumple_falso_rechazo"])
        else:
            fila |= dict(cumple=False, sprt_decision=SIN_UMBRAL)
        info = dict(getattr(met, "info", {}))
        fila |= dict(s_total=time.time() - t1, info=json.dumps(info, default=float))
        T.append(fila)
        for r, si, ri, fv in zip(pr, s, retira, S):
            P.append(dict(metodo=nombre, pieza=r["pieza"], sha256=r["sha256"], mala=r["clase"] == "mala",
                          defecto=r["defecto"], s=float(si), umbral=u, retira=bool(ri),
                          **{f"s_v{k}": float(v) for k, v in enumerate(fv)}))
        for d in sorted({r["defecto"] for r in pr if r["clase"] == "mala"}):
            mk = np.array([r["defecto"] == d for r in pr])
            D.append(dict(metodo=nombre, defecto=d, n=int(mk.sum()),
                          detectadas=np.nan if sin_umbral else int(retira[mk].sum())))
        log(f"  {nombre}: pierde {fila.get('perdidas')}/{int(y.sum())}, retira {fila.get('retiradas_buenas')}/"
            f"{int((~y).sum())} buenas, α' = {alfa:.4f} ({no_med} no medidas), cumple {fila['cumple']}, "
            f"SPRT {fila.get('sprt_decision')} en {fila.get('sprt_malas')}, {time.time() - t1:.0f} s")
        for nom, filas_ in (("metodos", T), ("puntajes", P), ("por_defecto", D)):
            pd.DataFrame(filas_).to_csv(RESULTADOS / f"tableta_roja_{nom}{SUF}.csv", index=False)
        del met
        gc.collect()
        torch.cuda.empty_cache()

    cumplen = [r["metodo"] for r in T if r.get("cumple")]
    resumen = dict(cumplen=cumplen, demostrado=bool(cumplen), alfa=ALFA, max_perdidas=MAX_PERDIDAS,
                   max_retiradas=MAX_RETIRADAS, sprt=dict(p0=P0, p1=P1, a=A, b=B, n_max=N_FIJA, c_max=C_FIJA),
                   minutos=round((time.time() - t0) / 60, 1), dispositivo=disp, humo=HUMO,
                   solo_informa=COMPLETO)
    for nom, filas_ in (("metodos", T), ("puntajes", P), ("por_defecto", D)):
        pd.DataFrame(filas_).to_csv(RESULTADOS / f"tableta_roja_{nom}{SUF}.csv", index=False)
    salida.write_text(json.dumps(resumen, indent=1, ensure_ascii=False))
    log(f"cumplen: {cumplen or 'ninguno'} · {resumen['minutos']} min")


if __name__ == "__main__":
    main()
