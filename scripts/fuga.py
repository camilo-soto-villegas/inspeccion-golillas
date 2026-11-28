"""P2 · ¿Hay fuga de datos en MANTA? Busca piezas de prueba casi idénticas a una de entrenamiento.

Solo informa: valida la tabla de e13, no la cambia. Corre en CPU (OpenCV y NumPy, sin GPU).

Hash perceptual propio (pHash por DCT, Zauner 2010): cada vista se pasa a gris, se lleva a
32 × 32 px, se toma la DCT 2D y se quedan los 8 × 8 coeficientes de más baja frecuencia sin el
de continua; cada bit dice si el coeficiente supera la mediana. Son 63 bits por vista. La
distancia entre dos piezas es la media de las distancias de Hamming de sus 5 vistas.

Umbral (justificado con los mismos datos, no con un número de costumbre): las piezas que
calibran y las que ajustan son buenas de entrenamiento distintas. La distancia de cada una que
calibra a su vecina más cercana entre las que ajustan es la referencia de «dos piezas distintas
del mismo montaje». El umbral es su percentil 1, y cada pieza de prueba se compara con el mismo
banco (las que ajustan), porque con un banco más grande la vecina sale más cerca por construcción. Sin fuga, cerca del 1 % de las piezas de prueba
queda bajo el umbral por azar; con fuga, muchas más. La comparación es una binomial exacta
contra el 1 % (una cola). Además se cuentan los duplicados exactos (misma SHA-256 del sello).

Uso: python scripts/fuga.py   (escribe resultados/fuga_manta.csv y fuga_manta.json)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.stats import binomtest

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from golillas import conjuntos, sello  # noqa: E402

TIPOS = ("manta_red_washer", "manta_yellow_green_washer")
PERCENTIL = 1.0  # % de la referencia «piezas distintas» que queda bajo el umbral


def phash(vista: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(vista, cv2.COLOR_BGR2GRAY) if vista.ndim == 3 else vista
    d = cv2.dct(cv2.resize(g, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32))[:8, :8].ravel()[1:]
    return d > np.median(d)


def hashes(conjunto: str, grupo: str) -> tuple[list[str], np.ndarray, list[str]]:
    piezas = conjuntos.sellado(conjunto, grupo)
    H = np.stack([np.stack([phash(v) for v in p.vistas]) for p in piezas])  # piezas × vistas × 63
    return [p.id for p in piezas], H, [("mala:" + p.defecto) if p.mala else "buena" for p in piezas]


def vecina(A: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Distancia media de Hamming (por vista) de cada pieza de A a su vecina más cercana en B."""
    D = np.zeros((len(A), len(B)))
    for v in range(A.shape[1]):
        D += (A[:, v, None, :] != B[None, :, v, :]).sum(-1)
    D /= A.shape[1]
    j = D.argmin(1)
    return D[np.arange(len(A)), j], j


def main() -> None:
    filas, resumen = [], {}
    for t in TIPOS:
        ida, Ha, _ = hashes(t, "ajusta")
        idc, Hc, _ = hashes(t, "calibra")
        idp, Hp, clase = hashes(t, "prueba")
        ref, _ = vecina(Hc, Ha)
        umbral = float(np.percentile(ref, PERCENTIL))
        # Misma referencia que la de las que calibran: la vecina se busca solo entre las que ajustan.
        # Con un banco más grande la vecina más cercana sale más cerca por construcción.
        idt = ida
        dp, jp = vecina(Hp, Ha)
        bajo = int((dp <= umbral).sum())
        sha = {}
        for g in ("ajusta", "calibra", "prueba"):
            for r in sello.leer(t, g):
                sha.setdefault(r["sha256"], []).append(g)
        exactos = sum(1 for gs in sha.values() if "prueba" in gs and len(gs) > 1)
        resumen[t] = dict(
            umbral_bits=umbral, ref_mediana=float(np.median(ref)), ref_min=float(ref.min()),
            prueba_mediana=float(np.median(dp)), prueba_min=float(dp.min()),
            prueba_bajo_umbral=bajo, n_prueba=len(dp),
            p_binomial=float(binomtest(bajo, len(dp), PERCENTIL / 100, alternative="greater").pvalue),
            duplicados_exactos=exactos)
        for i, d, j, c in zip(idp, dp, jp, clase):
            filas.append(dict(tipo=t, pieza=i, clase=c, vecina=idt[j], distancia=round(float(d), 2),
                              bajo_umbral=bool(d <= umbral)))
        print(t, json.dumps(resumen[t]))
    out = RAIZ / "resultados"
    import pandas as pd
    pd.DataFrame(filas).to_csv(out / "fuga_manta.csv", index=False)
    (out / "fuga_manta.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
