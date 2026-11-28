"""P3 · Galería de las malas de MANTA que ningún método detecta en e13 (solo informa).

Lee `resultados/e13_perdidas_todos.csv` (de `scripts/combinaciones.py`), toma de cada pieza la vista
donde la máscara del defecto es más grande y recorta alrededor del defecto, con su contorno en verde.
Una figura por golilla en `docs/figuras/e13_perdidas_<tipo>.png`.

Las figuras muestran imágenes de MANTA (Fan et al., CVPR 2025) y quedan bajo CC BY-NC-SA 4.0
(ADR 0017). Las imágenes del dataset no se suben al repo; solo estas figuras derivadas.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from golillas import conjuntos, sello  # noqa: E402

LADO = 96  # px del recorte, centrado en el defecto (la vista mide 256 × 256)
NOMBRE = {"manta_red_washer": "roja", "manta_yellow_green_washer": "amarillo-verde"}
PIE = "Imágenes de MANTA (Fan et al., CVPR 2025), CC BY-NC-SA 4.0. Contorno verde: máscara del defecto de los autores."


def recorte(img: np.ndarray, mascara: np.ndarray) -> tuple[np.ndarray, int]:
    vistas = conjuntos.vistas_manta(img)
    mvistas = conjuntos.vistas_manta(mascara)
    v = int(np.argmax([(m > 0).sum() for m in mvistas]))
    im, m = vistas[v].copy(), (mvistas[v] > 0)
    if m.ndim == 3:
        m = m.any(-1)
    cont, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(im, cont, -1, (0, 255, 0), 1)
    yy, xx = np.nonzero(m)
    cy, cx = (int(yy.mean()), int(xx.mean())) if len(yy) else (im.shape[0] // 2, im.shape[1] // 2)
    h = LADO // 2
    y0, x0 = np.clip(cy - h, 0, im.shape[0] - LADO), np.clip(cx - h, 0, im.shape[1] - LADO)
    return cv2.cvtColor(im[y0:y0 + LADO, x0:x0 + LADO], cv2.COLOR_BGR2RGB), v


def main() -> None:
    perdidas = pd.read_csv(RAIZ / "resultados" / "e13_perdidas_todos.csv")
    for tipo, g in perdidas.groupby("conjunto"):
        filas = {r["pieza"]: r for r in sello.cargar(tipo, "prueba", conjuntos.raiz_de(tipo))}
        n = len(g)
        cols = min(n, 5)
        fil = int(np.ceil(n / cols))
        fig, ejes = plt.subplots(fil, cols, figsize=(2.2 * cols, 2.9 * fil + 0.6), squeeze=False)
        for ax in ejes.ravel():
            ax.axis("off")
        for ax, (_, p) in zip(ejes.ravel(), g.iterrows()):
            r = filas[p["pieza"]]
            img = cv2.imread(str(r["ruta"]), cv2.IMREAD_COLOR)
            msk = cv2.imread(str(r["ruta_mascara"]), cv2.IMREAD_GRAYSCALE)
            rec, v = recorte(img, msk)
            ax.imshow(rec)
            ax.set_title(f"{p['defecto']}\n…{p['pieza'][-5:]} · vista {v}", fontsize=8)
        fig.suptitle(f"Golilla {NOMBRE[tipo]}: las {n} malas que ninguno de los 7 métodos detecta (e13)", fontsize=10)
        fig.text(0.5, 0.01, PIE, ha="center", fontsize=6)
        fig.tight_layout(rect=(0, 0.04, 1, 0.95))
        salida = RAIZ / "docs" / "figuras" / f"e13_perdidas_{NOMBRE[tipo].replace('-', '_')}.png"
        fig.savefig(salida, dpi=150)
        print(salida.name, n)


if __name__ == "__main__":
    main()
