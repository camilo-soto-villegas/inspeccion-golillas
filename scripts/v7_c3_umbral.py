"""C3 de la v7 (ADR 0023): cómo cambian juntos el falso positivo y a90/95 al mover el umbral.

Para cada método de e13 y cada golilla de MANTA, recorre como umbral cada puntaje finito observado en
la prueba (más el umbral conformal de e13 y el punto del 5 %). En cada umbral:
- falso positivo: buenas de prueba retiradas (148 y 144), con su intervalo exacto de Clopper-Pearson
  del 95 % (el mismo método de `golillas.decision.ic_exacto`);
- a90/95: el modelo de C1 (`scripts/v7_c1_pod.py`, `curva_pod`) con detectada = puntaje sobre el umbral.

Se retira si el puntaje supera el umbral (`s > u`, como en e13); un puntaje infinito (la clásica no
midió la pieza) se retira siempre. Se marcan dos puntos: el umbral conformal de e13 y el umbral más
permisivo con a lo más el 5 % de buenas retiradas (`punto_roc` del ADR 0019, `scripts/combinaciones.py`).
**No elige un umbral:** las buenas de prueba ya se miraron, y la curva solo muestra el intercambio.

Salidas: `resultados/v7_c3_umbral.csv` (una fila por umbral), `resultados/v7_c3_resumen.csv` y
`docs/figuras/v7_c3_umbral.png`. Son unos 1.000 ajustes con su cota: corre en norea (CPU, ~1 min):
    python scripts/v7_c3_umbral.py
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import binomtest  # noqa: E402

RAIZ = Path(__file__).resolve().parents[1]


def _modulo(nombre: str):
    spec = importlib.util.spec_from_file_location(nombre, RAIZ / "scripts" / f"{nombre}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


pod = _modulo("v7_c1_pod")
comb = _modulo("combinaciones")


def cp_alto(k: int, n: int) -> float:
    return float(binomtest(int(k), int(n)).proportion_ci(0.95, method="exact").high)


def recorrer(pun: pd.DataFrame, malas: pd.DataFrame, conjunto: str, metodo: str) -> pd.DataFrame:
    s = pun[(pun.conjunto == conjunto) & (pun.metodo == metodo)]
    sb = s[~s.mala].s.to_numpy(float)
    m = malas[(malas.conjunto == conjunto) & (malas.metodo == metodo)].sort_values("pieza")
    sm, area = m.s.to_numpy(float), m.a_max.to_numpy(float)
    x, grupo = np.log(area), m.grupo.to_numpy()
    u_e13 = float(s.umbral.iloc[0])
    u_5, _, _ = comb.punto_roc(s.s.to_numpy(float), s.mala.to_numpy(bool))
    umbrales = np.unique(np.r_[s.s[np.isfinite(s.s)].to_numpy(float), u_e13, u_5])
    umbrales = umbrales[np.isfinite(umbrales)]
    cache, filas = {}, []
    for u in umbrales:
        det = (sm > u).astype(float)
        clave = det.tobytes()
        if clave not in cache:
            f = pod.curva_pod(x, det, area, grupo)
            cache[clave] = dict(estado=f["estado"], a90_95=f["a90_95"] if f["estado"] == "curva" else np.nan)
        fp = int((sb > u).sum())
        marca = "/".join(n for n, v in (("e13", u_e13), ("5 %", u_5)) if v == u)
        filas.append(dict(conjunto=conjunto, metodo=metodo, umbral=u, marca=marca, detectadas=int(det.sum()),
                          malas=len(sm), falsas=fp, buenas=len(sb), fp=fp / len(sb), fp_cp_alto=cp_alto(fp, len(sb)),
                          area_max=float(area.max()), area_mediana=float(np.median(area))) | cache[clave])
    return pd.DataFrame(filas)


def resumir(T: pd.DataFrame) -> pd.DataFrame:
    filas = []
    for (conjunto, metodo), t in T.groupby(["conjunto", "metodo"], sort=False):
        fila = dict(conjunto=conjunto, metodo=metodo)
        for etiqueta in ("e13", "5 %"):
            r = t[t.marca.str.contains(etiqueta, regex=False)].iloc[0]
            pre = "e13" if etiqueta == "e13" else "p5"
            fila |= {f"{pre}_falsas": int(r.falsas), f"{pre}_fp": r.fp, f"{pre}_detectadas": int(r.detectadas),
                     f"{pre}_a90_95": r.a90_95, f"{pre}_estado": r.estado}
        ok = t[(t.estado == "curva") & (t.a90_95 <= t.area_max)]
        fila["fp_min_con_a90_95_en_rango"] = float(ok.fp.min()) if len(ok) else np.nan
        med = t[(t.estado == "curva") & (t.a90_95 <= t.area_mediana)]
        fila["fp_min_asegura_mediana"] = float(med.fp.min()) if len(med) else np.nan
        filas.append(fila)
    return pd.DataFrame(filas)


def figura(T: pd.DataFrame) -> None:
    plt.rcParams.update({
        "figure.facecolor": pod.SUPERFICIE, "axes.facecolor": pod.SUPERFICIE, "savefig.facecolor": pod.SUPERFICIE,
        "axes.edgecolor": pod.EJE, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": pod.GRILLA, "grid.linewidth": 0.6, "axes.axisbelow": True, "font.size": 9,
        "axes.titlelocation": "left", "axes.labelcolor": pod.TINTA2, "xtick.color": pod.TINTA2,
        "ytick.color": pod.TINTA2, "text.color": pod.TINTA, "savefig.dpi": 150, "savefig.bbox": "tight",
    })
    fig, axs = plt.subplots(2, len(pod.METODOS), figsize=(17, 6.8), sharex=True, sharey=True)
    for i, conjunto in enumerate(pod.CONJUNTOS):
        for j, metodo in enumerate(pod.METODOS):
            ax = axs[i, j]
            t = T[(T.conjunto == conjunto) & (T.metodo == metodo)].sort_values("umbral")
            amax, amed = t.area_max.iloc[0], t.area_mediana.iloc[0]
            ax.axhspan(amax, pod.VISTA_PX, color=pod.GRILLA, alpha=0.6, lw=0, zorder=0)
            ax.axhline(amed, color=pod.TINTA2, lw=0.7, ls=":")
            ax.axvline(5, color=pod.TINTA2, lw=0.7, ls=":")
            c = t[t.estado == "curva"]
            ax.plot(100 * c.fp, np.minimum(c.a90_95, pod.VISTA_PX), color=pod.AZUL, lw=1.4, marker=".", ms=3)
            for etiqueta, color in (("e13", pod.NARANJA), ("5 %", pod.TINTA)):
                r = t[t.marca.str.contains(etiqueta, regex=False)].iloc[0]
                if r.estado == "curva":
                    ax.plot(100 * r.fp, min(r.a90_95, pod.VISTA_PX), "o", color=color, ms=6, mfc="none" if
                            etiqueta == "5 %" else color, mew=1.5, zorder=5)
            r = t[t.marca.str.contains("e13", regex=False)].iloc[0]
            ax.set_title(f"{metodo}\ne13: {int(r.falsas)}/{int(r.buenas)} falsas, detecta {int(r.detectadas)}",
                         fontsize=9)
            ax.set_yscale("log")
            ax.set_ylim(50, pod.VISTA_PX)
            ax.set_xlim(0, 40)
            if j == 0:
                ax.set_ylabel(f"{pod.CONJUNTOS[conjunto]}\na90/95 (px)")
            if i == 1:
                ax.set_xlabel("buenas retiradas (%)")
    fig.suptitle("C3 · Falso positivo contra a90/95 al mover el umbral (MIL-HDBK-1823A), con las buenas y malas de "
                 "prueba de MANTA. No se elige umbral: las buenas de prueba ya se miraron\nAzul: cada umbral "
                 "observado; punto naranja: umbral de e13; círculo negro: el más permisivo con ≤ 5 % de falsas. "
                 "Gris: a90/95 sobre el defecto más grande (no llega). Punteada horizontal: mediana de los defectos.",
                 x=0.01, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(pod.FIG / "v7_c3_umbral.png")
    plt.close(fig)


def main() -> None:
    pun = pd.read_csv(pod.RES / "e13_metodos_puntajes.csv")
    malas = pod.datos().merge(pun[pun.mala][["conjunto", "metodo", "pieza", "s"]], on=["conjunto", "metodo", "pieza"])
    T = pd.concat([recorrer(pun, malas, c, m) for c in pod.CONJUNTOS for m in pod.METODOS], ignore_index=True)
    T.to_csv(pod.RES / "v7_c3_umbral.csv", index=False, float_format="%.6g")
    R = resumir(T)
    R.to_csv(pod.RES / "v7_c3_resumen.csv", index=False, float_format="%.6g")
    figura(T)
    pd.set_option("display.width", 250)
    print(R.to_string(index=False, float_format=lambda v: f"{v:.4g}"))


if __name__ == "__main__":
    main()
