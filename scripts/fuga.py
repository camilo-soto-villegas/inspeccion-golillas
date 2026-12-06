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
banco (las que ajustan), porque con un banco más grande la vecina sale más cerca por construcción.
Sin fuga, cerca del 1 % de las piezas de prueba queda bajo el umbral por azar; con fuga, muchas más.
La comparación es una binomial exacta contra el 1 % (una cola). Además se cuentan los duplicados
exactos (misma SHA-256 del sello).

Uso: python scripts/fuga.py   (escribe resultados/fuga_manta.csv y fuga_manta.json)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from golillas import conjuntos, sello  # noqa: E402
from golillas.fuga import phash, resumir, vecina  # noqa: E402

TIPOS = ("manta_red_washer", "manta_yellow_green_washer")


def hashes(conjunto: str, grupo: str) -> tuple[list[str], np.ndarray, list[str]]:
    piezas = conjuntos.sellado(conjunto, grupo)
    H = np.stack([np.stack([phash(v) for v in p.vistas]) for p in piezas])  # piezas × vistas × 63
    return [p.id for p in piezas], H, [("mala:" + p.defecto) if p.mala else "buena" for p in piezas]


def main() -> None:
    filas, resumen = [], {}
    for t in TIPOS:
        ida, Ha, _ = hashes(t, "ajusta")
        idc, Hc, _ = hashes(t, "calibra")
        idp, Hp, clase = hashes(t, "prueba")
        ref, _ = vecina(Hc, Ha)
        # Misma referencia que la de las que calibran: la vecina se busca solo entre las que ajustan.
        # Con un banco más grande la vecina más cercana sale más cerca por construcción.
        idt = ida
        dp, jp = vecina(Hp, Ha)
        sha = {}
        for g in ("ajusta", "calibra", "prueba"):
            for r in sello.leer(t, g):
                sha.setdefault(r["sha256"], []).append(g)
        exactos = sum(1 for gs in sha.values() if "prueba" in gs and len(gs) > 1)
        resumen[t] = resumir(ref, dp) | dict(duplicados_exactos=exactos)
        umbral = resumen[t]["umbral_bits"]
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
