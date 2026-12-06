"""Recalibra `golillas/calibracion.json` con el umbral conformal «dejar una fuera» (#28, ADR 0011, 2026-12-06).

El umbral de Hotelling no calza con StandardScaler + Ledoit-Wolf (falsa alarma real unas 18 veces menor que
la declarada). Aquí el modelo es el mismo, Mahalanobis² sobre los 4 rasgos del inspector, pero el umbral sale
de las propias 15 buenas reales: cada una se puntúa con un modelo ajustado sin ella y el umbral es el mayor de
esos 15 puntajes (conformal con α = 1/16 = 6,25 %, el menor que 15 buenas permiten), por la razón de escala
n contra n − 1 (`golillas.decision.Mahalanobis`). Los rasgos y las decisiones de la cadena no cambian: se
leen del propio `calibracion.json` y de `resultados/decisiones.json`, y los rasgos de las buenas, de
`resultados/e05_rasgos.csv` (split «real»). Segundos en CPU:
    python scripts/calibrar_inspector.py            (escribe golillas/calibracion.json)
    python scripts/calibrar_inspector.py --ver      (solo imprime el umbral nuevo y el anterior)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

from golillas.decision import calibrar_conformal

RAIZ = Path(__file__).resolve().parents[1]
CAL = RAIZ / "golillas" / "calibracion.json"


def main() -> None:
    cal = json.loads(CAL.read_text(encoding="utf-8"))
    nuevo = calibrar_conformal(cal, pd.read_csv(RAIZ / "resultados" / "e05_rasgos.csv"))
    print(f"umbral: {cal['parametros']['umbral']:.2f} ({cal['modelo']}) -> {nuevo['parametros']['umbral']:.2f} "
          f"({nuevo['modelo']}, p = {nuevo['parametros']['p']:.4f})")
    if "--ver" not in sys.argv:
        CAL.write_text(json.dumps(nuevo, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
