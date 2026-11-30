"""Rama D (v7) · Portada del README: una golilla buena y una mala de MANTA, y la cuenta de 149.

Muestra la vista 1 de la primera buena de prueba de la golilla roja (por nombre) y la misma vista de
`mechanics_red_washer_02103`, un fragmento que los 7 métodos de e13 retiran, con el contorno de la
máscara de los autores (gris ≥ 128, como en C1). Al lado, 149 casillas: las malas que hacen falta
para demostrar una no detección menor al 2 % con 95 % de confianza sin perder ninguna
((1 − 0,02)^149 ≤ 0,05, ADR 0017), con las 74 que trae la golilla roja de MANTA, el set público
que más trae (ADR 0022).

Solo dibuja: no calcula nada nuevo. Corre donde están las imágenes de MANTA (CPU, segundos).
La figura muestra imágenes de MANTA (Fan et al., CVPR 2025) y queda bajo CC BY-NC-SA 4.0, sin uso
comercial (data/ATRIBUCIONES.md). Las imágenes del dataset no se suben al repo.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from golillas import conjuntos, sello  # noqa: E402


def _modulo(nombre: str):
    spec = importlib.util.spec_from_file_location(nombre, RAIZ / "scripts" / f"{nombre}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


pod = _modulo("v7_c1_pod")  # solo por sus colores

TIPO = "manta_red_washer"
MALA = "mechanics_red_washer_02103"  # fragmento; retirado por los 7 métodos (e13_metodos_puntajes.csv)
VISTA = 1  # donde su máscara es más grande (v7_c1_areas.csv)
FALTAN, HAY = 149, 74  # cuenta de cero fallas (ADR 0017) y malas de prueba de la golilla roja (e13)
COLUMNAS = 15
PIE = ("Imágenes de MANTA (Fan et al., CVPR 2025), CC BY-NC-SA 4.0, sin uso comercial. "
       "Contorno: máscara del defecto de los autores.")


def vista(ruta: Path) -> np.ndarray:
    img = cv2.imread(str(ruta), cv2.IMREAD_COLOR)
    return cv2.cvtColor(conjuntos.vistas_manta(img)[VISTA], cv2.COLOR_BGR2RGB)


def main() -> None:
    filas = sello.cargar(TIPO, "prueba", conjuntos.raiz_de(TIPO))
    buena = min((r for r in filas if r["clase"] == "buena"), key=lambda r: r["pieza"])
    mala = next(r for r in filas if r["pieza"] == MALA)
    mascara = conjuntos.vistas_manta(cv2.imread(str(mala["ruta_mascara"]), cv2.IMREAD_GRAYSCALE))[VISTA]

    plt.rcParams.update({
        "figure.facecolor": pod.SUPERFICIE, "savefig.facecolor": pod.SUPERFICIE, "font.size": 10,
        "text.color": pod.TINTA, "savefig.dpi": 150, "savefig.bbox": "tight",
    })
    fig = plt.figure(figsize=(12, 4.4))
    rejilla = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.75], wspace=0.08)
    for k, (titulo, img) in enumerate((("Buena", vista(buena["ruta"])),
                                        ("Mala: fragmento", vista(mala["ruta"])))):
        ax = fig.add_subplot(rejilla[k])
        ax.imshow(img)
        if k == 1:
            ax.contour(mascara >= 128, levels=[0.5], colors=[pod.NARANJA], linewidths=1.6)
        ax.set_title(titulo, loc="left", fontsize=11, fontweight="bold")
        ax.axis("off")

    ax = fig.add_subplot(rejilla[2])
    filas_rejilla = int(np.ceil(FALTAN / COLUMNAS))
    for i in range(FALTAN):
        f, c = divmod(i, COLUMNAS)
        lleno = i < HAY
        ax.add_patch(Rectangle((c + 0.08, filas_rejilla - 1 - f + 0.08), 0.84, 0.84,
                               facecolor=pod.AZUL if lleno else pod.SUPERFICIE,
                               edgecolor=pod.AZUL if lleno else pod.EJE, linewidth=0.8))
    ax.set_xlim(0, COLUMNAS)
    ax.set_ylim(-1.6, filas_rejilla)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(f"Demostrar < 2 % de no detección pide al menos {FALTAN} malas de un tipo, sin perder ninguna",
                 loc="left", fontsize=11, fontweight="bold")
    for y, lleno, texto in ((-0.55, True, f"{HAY}: las que trae MANTA (golilla roja), el set público que más trae"),
                            (-1.35, False, f"{FALTAN - HAY}: las que faltan. Con {FALTAN} y 0 perdidas, "
                                           "la cota unilateral del 95 % queda < 2 %")):
        ax.add_patch(Rectangle((0.08, y - 0.3), 0.6, 0.6, facecolor=pod.AZUL if lleno else pod.SUPERFICIE,
                               edgecolor=pod.AZUL if lleno else pod.EJE, linewidth=0.8, clip_on=False))
        ax.text(0.95, y, texto, color=pod.TINTA if lleno else pod.TINTA2, fontsize=9, va="center")
    fig.text(0.125, 0.0, PIE, fontsize=7, color=pod.TINTA2)
    salida = RAIZ / "docs" / "figuras" / "v7_portada.png"
    fig.savefig(salida)
    print(salida.name, buena["pieza"], mala["pieza"])


if __name__ == "__main__":
    main()
