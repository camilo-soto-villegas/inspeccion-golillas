"""e16: el sistema simulado con cada detector de e13 (#24, ADR 0028).

Pasa los puntajes de prueba y la latencia de cada método de e13 por la línea simulada por eventos (#23,
ADR 0012) y mide lo que sale de la **línea**, no del detector: cuántas malas pasan y cuántas buenas se retiran,
con las pérdidas por plazo (la decisión llega después de que la pieza pasó el soplador) y por soplo (el chorro
no la saca). Al lado van las tasas del detector solo (las mismas piezas, sin línea).

Dos límites distintos, que no se deben confundir:
- **Plazo**: la decisión de una pieza tiene que llegar antes de que ella llegue al soplador, o sea en
  L / v segundos. Lo fija la latencia del método y la distancia cámara-soplador; con N trabajadores no mejora.
- **Capacidad**: cuántas piezas por segundo procesa la visión. Con N trabajadores en paralelo es
  N / latencia; si la cinta trae más piezas que eso, se arma una cola y las decisiones llegan cada vez más tarde.

La latencia es la p95 (`ms_cpu_p95`) si el CSV de e13 la trae; si no, la mediana (`ms_cpu`) y la columna
`fuente_ms` lo dice. El CSV de la v7 solo trae la mediana.

Cada pieza de la línea es una de las piezas de prueba de MANTA (con su puntaje y su decisión ya guardados),
sorteada de su clase. No se abre ninguna imagen. La física de la línea es la que tiene fuente (docs/valores.md,
filas 53 a 60); lo que no la tiene (chorro, encoder, sensor) queda en su valor neutro y se barre en e07.

Uso (solo CPU):
    python experimentos/e16_sistema.py [--sufijo _v8] [--estrategia encoder]
Lee resultados/e13_metodos{SUF}.csv y e13_metodos_puntajes{SUF}.csv; escribe resultados/e16_sistema{SUF}.csv y
docs/figuras/e16_sistema{SUF}.png.
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from comun import AQUA, AZUL, GRIS, NARANJA, RESULTADOS, TINTA2, estilo, guardar
from matplotlib import pyplot as plt

from golillas import corrida
from golillas.linea import ESTRATEGIAS, Parametros, simular

VELOCIDADES = [25, 50, 100, 250, 500, 1000]  # mm/s de la cinta
TRABAJADORES = (1, 4)
N_PIEZAS = 1000  # piezas por corrida
P_MALA = 0.20  # más malas que en e07 (10 %) para que cada tasa salga de ~200 piezas; no cambia la separación
PASO_PIEZAS = 86.0  # mm entre piezas (16 + 30 + 40 de la fila generada): da las piezas por segundo de la cinta


def argumento(nombre, defecto=""):
    for i, a in enumerate(sys.argv):
        if a == nombre and i + 1 < len(sys.argv):
            return sys.argv[i + 1]
    return defecto


def latencia(fila) -> tuple[float, str]:
    """(ms, fuente): la p95 si la fila la trae y es finita; si no, la mediana."""
    p95 = fila.get("ms_cpu_p95", np.nan)
    if pd.notna(p95):
        return float(p95), "p95"
    return float(fila["ms_cpu"]), "mediana"


def leer(sufijo: str = "") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Las latencias y los puntajes por pieza de e13, con el sufijo de la corrida (`_v8`, o vacío para la v7)."""
    return (pd.read_csv(RESULTADOS / f"e13_metodos{sufijo}.csv"),
            pd.read_csv(RESULTADOS / f"e13_metodos_puntajes{sufijo}.csv"))


def tasas_detector(piezas: pd.DataFrame) -> dict:
    """Malas que pasan y buenas retiradas del detector solo, sobre las piezas de prueba."""
    malas, buenas = piezas[piezas.mala], piezas[~piezas.mala]
    return dict(det_malas_pasan=float(1 - malas.retira.mean()), det_buenas_retiradas=float(buenas.retira.mean()),
                n_malas_prueba=len(malas), n_buenas_prueba=len(buenas))


def vision_desde(piezas: pd.DataFrame, ms: float):
    """`vision(pieza, rng)` de la línea: toma una pieza de prueba de su clase y devuelve su decisión y la latencia.

    Recorre las piezas de cada clase en orden al azar (se vuelve a barajar al agotarlas), en vez de sortear con
    reemplazo: así las tasas del sistema difieren de las del detector por la línea y no por el azar del sorteo."""
    por_clase = {c: piezas[piezas.mala == c].retira.to_numpy(bool) for c in (True, False)}
    turno = {True: [], False: []}

    def vision(p, rng):
        if not turno[p.mala]:
            turno[p.mala] = list(rng.permutation(len(por_clase[p.mala])))
        return bool(por_clase[p.mala][turno[p.mala].pop()]), ms

    return vision


def limite(ms: float, plazo_ms: float, t_captura_ms: float, perdida_plazo: float) -> str:
    """Qué límite domina. «plazo»: la latencia sola no cabe antes del soplador. «capacidad»: la latencia cabe,
    pero la cola hace llegar tarde más del 2 % de las malas. «ninguno»: ninguna de las dos."""
    if ms + t_captura_ms > plazo_ms:
        return "plazo"
    return "capacidad" if perdida_plazo > 0.02 else "ninguno"


def correr(piezas: pd.DataFrame, ms: float, v0: float, n: int, estrategia: str, semilla: int) -> dict:
    par = Parametros(v0=v0, p_mala=P_MALA, trabajadores=n, dt=min(0.002, 0.5 / v0)).con_variabilidad()
    sim = simular(par, estrategia, vision_desde(piezas, ms), duracion=N_PIEZAS * PASO_PIEZAS / v0, semilla=semilla)
    r = sim.resumen()
    plazo_ms = 1000 * par.L / v0
    piezas_s = r["piezas_min"] / 60
    util = piezas_s * ms / 1000 / n
    return dict(
        v0=v0, trabajadores=n, estrategia=estrategia, plazo_ms=plazo_ms, piezas_s=piezas_s,
        capacidad_piezas_s=1000 * n / ms, utilizacion=util,
        limite=limite(ms, plazo_ms, 1000 * par.t_captura, r["malas_tarde"]),
        n_malas=r["malas"], n_buenas=r["buenas"],
        sis_malas_pasan=r["malas_pasan"], sis_buenas_retiradas=r["buenas_retiradas"],
        perd_no_vistas=r["malas_no_vistas"], perd_plazo=r["malas_tarde"], perd_soplo=r["malas_soplo_errado"],
        sis_buenas_arrastradas=r["buenas_arrastradas"], malas_pasan_avisadas=r["malas_pasan_avisadas"])


def tabla(metodos: pd.DataFrame, puntajes: pd.DataFrame, estrategia: str, velocidades=VELOCIDADES,
          trabajadores=TRABAJADORES) -> pd.DataFrame:
    filas = []
    for (conjunto, metodo), piezas in puntajes.groupby(["conjunto", "metodo"], sort=False):
        m = metodos[(metodos.conjunto == conjunto) & (metodos.metodo == metodo)]
        if m.empty or pd.isna(m.iloc[0].get("ms_cpu")):
            print(f"  sin latencia: {conjunto}/{metodo} (se omite)")
            continue
        ms, fuente = latencia(m.iloc[0])
        det = tasas_detector(piezas)
        for v0 in velocidades:
            for n in trabajadores:
                filas.append(dict(conjunto=conjunto, metodo=metodo, ms_usada=ms, fuente_ms=fuente, **det,
                                  **correr(piezas, ms, v0, n, estrategia, semilla=int(v0) * 10 + n)))
    return pd.DataFrame(filas)


def figura(T: pd.DataFrame, nombre: str, estrategia: str):
    """Una columna por método y una fila por tasa: el sistema (1 y 4 trabajadores) contra el detector solo.
    Promedio de los dos conjuntos de MANTA. La línea naranja marca la velocidad en que el plazo L / v iguala
    la latencia."""
    estilo()
    metodos = list(dict.fromkeys(T.metodo))
    fig, axs = plt.subplots(2, len(metodos), figsize=(2.4 * len(metodos), 5.4), sharex=True, sharey=True)
    for j, m in enumerate(metodos):
        d = T[T.metodo == m]
        for i, (col, det, titulo) in enumerate([("sis_malas_pasan", "det_malas_pasan", "malas que pasan (%)"),
                                                ("sis_buenas_retiradas", "det_buenas_retiradas",
                                                 "buenas retiradas (%)")]):
            ax = axs[i, j]
            for n, color in zip(TRABAJADORES, (AZUL, AQUA)):
                g = d[d.trabajadores == n].groupby("v0")[col].mean()
                ax.plot(g.index, 100 * g.values, "-o", color=color, lw=2, ms=4, label=f"sistema, {n} trabajador"
                        + ("es" if n > 1 else ""))
            ax.axhline(100 * d[det].mean(), color=GRIS, lw=1.5, ls="--", label="detector solo")
            v_plazo = 250 / (d.ms_usada.iloc[0] / 1000)
            if VELOCIDADES[0] < v_plazo < VELOCIDADES[-1]:
                ax.axvline(v_plazo, color=NARANJA, lw=1, ls=":")
            ax.set_xscale("log")
            ax.set_ylim(-3, 103)
            if i == 0:
                ax.set_title(f"{m}\n{d.ms_usada.iloc[0]:.0f} ms", fontsize=9)
            if j == 0:
                ax.set_ylabel(titulo)
            if i == 1:
                ax.set_xlabel("cinta (mm/s)", fontsize=8)
                ax.set_xticks(VELOCIDADES, [str(v) for v in VELOCIDADES], fontsize=7)
    h, et = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, et, loc="lower center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(f"Sistema simulado contra detector solo ({estrategia}, promedio de las 2 golillas de MANTA; "
                 "naranja: el plazo iguala la latencia)", x=0.01, ha="left", fontsize=10, color=TINTA2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    guardar(fig, nombre)


def main():
    sufijo = argumento("--sufijo")
    if argumento("--estrategia"):
        estrategia = argumento("--estrategia")
    else:
        estrategia = json.loads((RESULTADOS / "decisiones.json").read_text())["linea"]["opcion"]
    assert estrategia in ESTRATEGIAS, estrategia
    metodos, puntajes = leer(sufijo)
    T = tabla(metodos, puntajes, estrategia)
    T.to_csv(RESULTADOS / f"e16_sistema{sufijo}.csv", index=False)
    corrida.guardar_json(RESULTADOS / f"e16_sistema{sufijo}.csv",
                         corrida.metadatos(extra=dict(comando=sys.argv, estrategia=estrategia, sufijo=sufijo)))
    figura(T, f"e16_sistema{sufijo}.png", estrategia)
    if (T.fuente_ms == "mediana").all():
        print("  latencia: mediana (el CSV de e13 no trae ms_cpu_p95)")
    cols = ["conjunto", "metodo", "ms_usada", "v0", "trabajadores", "limite", "det_malas_pasan", "sis_malas_pasan",
            "det_buenas_retiradas", "sis_buenas_retiradas", "perd_plazo", "perd_soplo"]
    print(T[T.v0.isin([25, 100, 500])][cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
