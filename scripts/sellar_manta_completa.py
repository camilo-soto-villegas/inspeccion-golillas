"""Sello de las buenas nuevas de la MANTA completa (ADR 0021), sin decodificar ninguna imagen.

La MANTA completa trae las mismas piezas de la Tiny (mismo nombre, otra resolución) y unas 1.500
buenas de entrenamiento más por tipo. Este script comprueba, solo con nombres y bytes:
- que cada pieza de la Tiny está en la completa y en la misma partición;
- que la prueba de la completa es exactamente la de la Tiny (las mismas malas que ya usó e13);
y sella las buenas de entrenamiento que NO están en la Tiny: nunca se han visto. Escribe
data/sellos/manta_completa_<tipo>/buenas_nuevas.csv con su SHA-256 y bytes.

Uso: python scripts/sellar_manta_completa.py
"""

from __future__ import annotations

import csv
import hashlib
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from golillas import sello  # noqa: E402

TIPOS = ("red_washer", "yellow_green_washer")


def main() -> None:
    for tipo in TIPOS:
        raiz = sello.PUBLICO / f"manta_completa_{tipo}"
        tiny = {}
        for g in sello.GRUPOS:
            for r in sello.leer(f"manta_{tipo}", g):
                tiny[r["pieza"]] = "entrenamiento" if g in ("ajusta", "calibra") else "prueba"
        completa = {p.stem: ("entrenamiento", p) for p in (raiz / tipo / "train" / "good").glob("*.png")}
        completa |= {p.stem: ("prueba", p) for p in (raiz / tipo / "test").rglob("*.png")}
        faltan = [k for k in tiny if k not in completa]
        otra_particion = [k for k, v in tiny.items() if k in completa and completa[k][0] != v]
        prueba_completa = {k for k, v in completa.items() if v[0] == "prueba"}
        prueba_tiny = {k for k, v in tiny.items() if v == "prueba"}
        if faltan or otra_particion or prueba_completa != prueba_tiny:
            sys.exit(f"{tipo}: la completa no contiene a la Tiny como se esperaba "
                     f"(faltan {len(faltan)}, otra partición {len(otra_particion)})")
        nuevas = sorted((k, p) for k, (part, p) in completa.items() if part == "entrenamiento" and k not in tiny)
        destino = sello.SELLOS / f"manta_completa_{tipo}"
        destino.mkdir(parents=True, exist_ok=True)
        with open(destino / "buenas_nuevas.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["pieza", "archivo", "bytes", "sha256"])
            for k, p in nuevas:
                w.writerow([k, p.relative_to(raiz).as_posix(), p.stat().st_size,
                            hashlib.sha256(p.read_bytes()).hexdigest()])
        print(f"{tipo}: Tiny contenida ({len(tiny)} piezas, misma partición; prueba idéntica, "
              f"{len(prueba_tiny)} piezas); buenas nuevas selladas: {len(nuevas)}")


if __name__ == "__main__":
    main()
