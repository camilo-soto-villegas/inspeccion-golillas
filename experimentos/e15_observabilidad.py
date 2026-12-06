"""e15: por qué se escapa la protrusión (ADR 0026, exploratorio y pre-registrado).

Parte A (--geometria, solo CPU): para cada mala de la prueba de la tableta roja y de las golillas de
MANTA Tiny, y para cada vista con defecto, mide el área de la máscara en la vista original, en la de
256 px y en la entrada de cada modelo (su pre-procesador por defecto: reescalado y recorte), la
fracción que sobrevive al recorte, el área en celdas de la red y el contraste a 256 px. Aplica las
reglas H1 (tamaño) y H2 (recorte) fijadas en el ADR 0026 y cruza con los puntajes por vista ya
guardados de e14 y e13 (solo informa).

Parte B (--resolucion, GPU): AnomalyDINO con la vista sin reducir y entrada de 350 px, y Dinomaly
sin el recorte central (448 desde la vista sin reducir), con las mismas 289 que ajustan, las mismas
1.000 que calibran y el mismo α' de e14. Exploratorio: la prueba ya se abrió en e14.

Nada de esto cambia el resultado pre-registrado del ADR 0024.

Uso (en norea-node, entorno golillas-sota-venv):
    python experimentos/e15_observabilidad.py --geometria
    python experimentos/e15_observabilidad.py --resolucion [--metodos anomalydino,dinomaly] [--humo]
Escribe resultados/e15_geometria.csv, e15_geometria.json, e15_resolucion_*.csv y e15_resolucion.json.
"""

from __future__ import annotations

import json
import sys

import cv2
import numpy as np
import pandas as pd

from golillas import conjuntos, sello
from golillas.datos import RESULTADOS

LADO = conjuntos.LADO_TINY
# pre-procesador por defecto de cada método (anomalib 2.7.1 y patchcore_propio): (reescalado, recorte)
# y el lado de su celda en px de la entrada (ADR 0026, parte A)
ENTRADA = {
    "patchcore_propio": (224, None, 8),
    "patchcore": (256, None, 8),
    "padim": (256, None, 8),
    "anomalydino": (252, None, 14),
    "dinomaly": (448, 392, 14),
    "winclip": (240, None, 16),
}
CONJUNTOS = (sello.TABLETA, "manta_red_washer", "manta_yellow_green_washer")
PUNTAJES = {sello.TABLETA: "tableta_roja_puntajes.csv", "manta_red_washer": "e13_metodos_puntajes.csv",
            "manta_yellow_green_washer": "e13_metodos_puntajes.csv"}
ANILLO = 5  # px: ancho del anillo que rodea al defecto para el contraste


def quintos(img: np.ndarray) -> list[np.ndarray]:
    """Las 5 vistas de un PNG de MANTA (Tiny o completa), sin reducir."""
    w = img.shape[1] // conjuntos.VISTAS_MANTA
    return [img[:, k * w : (k + 1) * w] for k in range(conjuntos.VISTAS_MANTA)]


def en_entrada(m256: np.ndarray, lado: int, recorte: int | None) -> tuple[float, float]:
    """Área (px² de la entrada) y fracción que sobrevive al recorte, de una máscara fraccional de 256 px."""
    m = cv2.resize(m256, (lado, lado), interpolation=cv2.INTER_AREA if lado < LADO else cv2.INTER_LINEAR)
    total = float(m.sum())
    if recorte:
        a = (lado - recorte) // 2
        m = m[a : a + recorte, a : a + recorte]
    dentro = float(m.sum())
    return dentro, (dentro / total if total > 0 else np.nan)


def contraste(gris256: np.ndarray, m256: np.ndarray) -> float:
    dentro = m256 > 0.5
    if not dentro.any():
        dentro = m256 > 0
    anillo = cv2.dilate(dentro.astype(np.uint8), np.ones((2 * ANILLO + 1,) * 2, np.uint8)).astype(bool) & ~dentro
    if not dentro.any() or not anillo.any():
        return np.nan
    return float(abs(gris256[dentro].mean() - gris256[anillo].mean()))


def geometria_de(conjunto: str) -> list[dict]:
    filas = [r for r in sello.cargar(conjunto, "prueba", conjuntos.raiz_de(conjunto)) if r["clase"] == "mala"]
    out = []
    for r in filas:
        img = cv2.imread(str(r["ruta"]), cv2.IMREAD_COLOR)
        msk = cv2.imread(str(r["ruta_mascara"]), cv2.IMREAD_GRAYSCALE)
        if msk.shape[:2] != img.shape[:2]:
            raise ValueError(f"{r['pieza']}: la máscara mide {msk.shape} y la imagen {img.shape[:2]}")
        for k, (v, m) in enumerate(zip(quintos(img), quintos(msk))):
            m = (m > 127).astype(np.float32)
            if not m.any():
                continue
            m256 = cv2.resize(m, (LADO, LADO), interpolation=cv2.INTER_AREA)
            g256 = cv2.cvtColor(cv2.resize(v, (LADO, LADO), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
            f = dict(conjunto=conjunto, pieza=r["pieza"], defecto=r["defecto"], vista=k,
                     lado_original=v.shape[1], area_original=float(m.sum()), area_256=float(m256.sum()),
                     contraste=contraste(g256.astype(np.float32), m256))
            for met, (lado, rec, celda) in ENTRADA.items():
                a, frac = en_entrada(m256, lado, rec)
                f[f"area_{met}"], f[f"frac_{met}"], f[f"celdas_{met}"] = a, frac, a / celda**2
            out.append(f)
    return out


def lectura(g: pd.DataFrame) -> dict:
    """Reglas H1 y H2 del ADR 0026, sobre las vistas de la tableta."""
    t = g[g.conjunto == sello.TABLETA]
    pro, otros = t[t.defecto == "protrusion"], t[t.defecto != "protrusion"]

    def bajo1(d, met):
        return float((d[f"celdas_{met}"] < 1).mean())

    h1_pro = min(bajo1(pro, "anomalydino"), bajo1(pro, "dinomaly"))
    h1_pro_max = max(bajo1(pro, "anomalydino"), bajo1(pro, "dinomaly"))
    h1_otros = max(bajo1(otros, "anomalydino"), bajo1(otros, "dinomaly"))
    h1 = ("se apoya" if h1_pro >= 0.5 and h1_otros < 0.2 else
          "se descarta" if h1_pro_max < 0.2 else "sin decidir")
    h2_pro = float((pro["frac_dinomaly"] < 0.5).mean())
    h2 = "se apoya" if h2_pro >= 0.25 else "se descarta" if h2_pro < 0.10 else "sin decidir"
    por_defecto = (g.groupby(["conjunto", "defecto"])
                   .agg(vistas=("pieza", "size"), piezas=("pieza", "nunique"),
                        area_256_mediana=("area_256", "median"), contraste_mediana=("contraste", "median"),
                        celdas_anomalydino_mediana=("celdas_anomalydino", "median"),
                        celdas_dinomaly_mediana=("celdas_dinomaly", "median"),
                        frac_dinomaly_mediana=("frac_dinomaly", "median"))
                   .reset_index())
    return dict(
        H1=dict(resultado=h1, protrusion_bajo_1_celda_anomalydino=bajo1(pro, "anomalydino"),
                protrusion_bajo_1_celda_dinomaly=bajo1(pro, "dinomaly"),
                otros_bajo_1_celda_anomalydino=bajo1(otros, "anomalydino"),
                otros_bajo_1_celda_dinomaly=bajo1(otros, "dinomaly"),
                vistas_protrusion=len(pro), vistas_otros=len(otros)),
        H2=dict(resultado=h2, protrusion_pierde_mas_de_la_mitad_en_el_recorte=h2_pro,
                otros_pierden_mas_de_la_mitad=float((otros["frac_dinomaly"] < 0.5).mean())),
        por_defecto=por_defecto.to_dict("records"),
    )


def cruce(g: pd.DataFrame) -> pd.DataFrame:
    """Solo informa: fracción de vistas con defecto que cada método marca sobre su umbral, por tercil de celdas."""
    out = []
    for conjunto in CONJUNTOS:
        ruta = RESULTADOS / PUNTAJES[conjunto]
        if not ruta.exists():
            continue
        p = pd.read_csv(ruta)
        if "conjunto" in p.columns:
            p = p[p.conjunto == conjunto]
        gc = g[g.conjunto == conjunto]
        for met in ENTRADA:
            pm = p[p.metodo == met].set_index("pieza")
            if pm.empty:
                continue
            d = gc[gc.pieza.isin(pm.index)].copy()
            d["s"] = [pm.at[r.pieza, f"s_v{r.vista}"] for r in d.itertuples()]
            d["umbral"] = [pm.at[r.pieza, "umbral"] for r in d.itertuples()]
            d["marca"] = d.s > d.umbral
            for defecto, dd in d.groupby(d.defecto == "protrusion" if conjunto == sello.TABLETA else d.defecto):
                nombre = ("protrusion" if defecto is True else "otros") if conjunto == sello.TABLETA else defecto
                if len(dd) < 6:
                    continue
                dd = dd.assign(tercil=pd.qcut(dd[f"celdas_{met}"].rank(method="first"), 3, labels=[1, 2, 3]))
                for t, x in dd.groupby("tercil", observed=True):
                    out.append(dict(conjunto=conjunto, metodo=met, defecto=nombre, tercil=int(t), vistas=len(x),
                                    celdas_min=x[f"celdas_{met}"].min(), celdas_max=x[f"celdas_{met}"].max(),
                                    marcadas=float(x.marca.mean())))
    return pd.DataFrame(out)


def geometria():
    g = pd.DataFrame([f for c in CONJUNTOS for f in geometria_de(c)])
    g.to_csv(RESULTADOS / "e15_geometria.csv", index=False)
    lec = lectura(g)
    cr = cruce(g)
    cr.to_csv(RESULTADOS / "e15_cruce.csv", index=False)
    (RESULTADOS / "e15_geometria.json").write_text(json.dumps(lec, indent=1, ensure_ascii=False, default=float))
    print(json.dumps({k: v for k, v in lec.items() if k != "por_defecto"}, indent=1, ensure_ascii=False))
    print(pd.DataFrame(lec["por_defecto"]).round(2).to_string())
    if not cr.empty:
        print(cr[cr.conjunto == sello.TABLETA].round(2).to_string())


if __name__ == "__main__":
    if "--geometria" in sys.argv:
        geometria()
    elif "--resolucion" in sys.argv:
        from e15_resolucion import resolucion  # parte B, aparte: necesita torch y anomalib

        resolucion()
    else:
        print(__doc__)
