"""C1 de la v7 (ADR 0023): el tamaño de cada defecto de MANTA Tiny, medido en su máscara.

Lee la máscara sellada de cada mala de prueba (`ground_truth/<defecto>/<pieza>.png`, de 1.280 × 256 px:
5 vistas de 256 × 256), comprueba su huella contra `data/sellos/` antes de abrirla y cuenta los
píxeles marcados en cada vista. No abre las fotos, solo las máscaras.

Las máscaras de MANTA Tiny no son binarias: traen bordes suavizados, con niveles de gris de 1 a 254
(probablemente por la reducción a 256 px). Un píxel cuenta como defecto si vale 128 o más, la mitad
de 255. Es la precisión anotada en el ADR 0023 antes de correr la regresión: contar todo lo que no
es cero inflaría el área en ~13 % (mediana), y el umbral de 128 da casi lo mismo que el área
«suave» (suma / 255), que se guarda como control.

Escribe `resultados/v7_c1_areas.csv`, una fila por pieza mala:
- `a_v0` … `a_v4`: píxeles marcados en cada vista.
- `a_max`: el área en la vista donde el defecto es más grande. Es el tamaño «a» de la curva POD
  (ADR 0023, C1 paso 1), porque el puntaje de la pieza en la IA es el máximo de sus 5 vistas.
- `vista_max`: en qué vista está ese máximo.
- `a_total`: la suma de las 5 vistas (lectura secundaria).
- `a_max_suave`: suma de la vista de `a_max` dividida por 255 (control del umbral).
- `a_max_no_cero`: píxeles distintos de cero en esa vista (control: lo que se cuenta sin umbral).

No guarda imágenes ni máscaras. Corre donde están los datos, en CPU y en segundos:
    python scripts/v7_c1_areas.py
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from golillas import sello  # noqa: E402
from golillas.conjuntos import VISTAS_MANTA, raiz_de  # noqa: E402
from golillas.datos import RESULTADOS  # noqa: E402

CONJUNTOS = ("manta_red_washer", "manta_yellow_green_washer")
LADO = 256  # px de cada vista de MANTA Tiny
MARCADO = 128  # nivel de gris desde el que un píxel cuenta como defecto: la mitad de 255
SALIDA = RESULTADOS / "v7_c1_areas.csv"


def leer_mascara(ruta: Path) -> np.ndarray:
    """La máscara como matriz de 256 × 1.280 en niveles de gris."""
    m = cv2.imread(str(ruta), cv2.IMREAD_UNCHANGED)
    if m is None:
        raise ValueError(f"{ruta.name}: no se pudo leer")
    if m.ndim == 3:  # por si alguna viene en color: cuenta un píxel si cualquier canal está marcado
        m = m.max(axis=2)
    if m.shape != (LADO, VISTAS_MANTA * LADO):
        raise ValueError(f"{ruta.name}: mide {m.shape[1]} × {m.shape[0]}, se esperaba {VISTAS_MANTA * LADO} × {LADO}")
    return m


def vistas(m: np.ndarray) -> list[np.ndarray]:
    return [m[:, k * LADO : (k + 1) * LADO] for k in range(VISTAS_MANTA)]


def main() -> None:
    filas = []
    for conjunto in CONJUNTOS:
        malas = [r for r in sello.cargar(conjunto, "prueba", raiz_de(conjunto)) if r["clase"] == "mala"]
        for r in malas:
            v = vistas(leer_mascara(r["ruta_mascara"]))
            a = [int((x >= MARCADO).sum()) for x in v]
            k = int(np.argmax(a))
            fila = dict(conjunto=conjunto, pieza=r["pieza"], defecto=r["defecto"])
            fila |= {f"a_v{i}": ai for i, ai in enumerate(a)}
            fila |= dict(
                a_max=a[k],
                vista_max=k,
                a_total=sum(a),
                a_max_suave=round(float(v[k].sum()) / 255, 1),
                a_max_no_cero=int(np.count_nonzero(v[k])),
            )
            filas.append(fila)
        print(f"{conjunto}: {len(malas)} máscaras leídas y comprobadas contra el sello")
    with open(SALIDA, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0]))
        w.writeheader()
        w.writerows(filas)
    vacias = [f"{r['conjunto']}/{r['pieza']}" for r in filas if r["a_max"] == 0]
    print(f"{len(filas)} filas en {SALIDA.relative_to(RESULTADOS.parent)}; máscaras vacías: {len(vacias)} {vacias}")
    razon = np.array([r["a_max_suave"] / r["a_max"] for r in filas if r["a_max"]])
    inflado = np.array([r["a_max_no_cero"] / r["a_max"] for r in filas if r["a_max"]])
    print(f"suave / umbral: {razon.min():.3f} a {razon.max():.3f}", end="; ")
    print(f"sin umbral / umbral: mediana {np.median(inflado):.3f}")


if __name__ == "__main__":
    main()
