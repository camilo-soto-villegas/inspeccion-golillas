"""Inspecciona fotos de golillas desde la terminal (o desde un script supervisor de la línea).

    python -m golillas foto1.jpg [foto2.jpg ...]
    python -m golillas --perfil manta_red_washer --json fotos/*.png

Veredictos: APROBADA, RETIRAR, SIN_PIEZA (cuadro vacío, no es una mala) y NO_EVALUABLE (no se pudo
medir o la pieza queda fuera del dominio calibrado). Solo APROBADA deja pasar la pieza.

Código de salida: 0 si todas las fotos se inspeccionaron (el veredicto no cambia el código: léelo en
la salida), 2 si alguna no se pudo leer o falló, 1 si el uso es incorrecto (sin fotos, perfil
desconocido u opción inválida).

Con --json se imprime una línea por foto: archivo, estado, puntaje, umbral, razones, ms y, si falló, error.
Un puntaje o umbral no finito sale como null.
"""

from __future__ import annotations

import argparse
import json
import sys

import cv2
import numpy as np

from .inspector import ImagenInvalida, Inspector, Veredicto, tipos_disponibles

ETIQUETA = {Veredicto.APROBADA: "APROBADA", Veredicto.RETIRAR: "RETIRAR", Veredicto.SIN_PIEZA: "SIN PIEZA",
            Veredicto.NO_EVALUABLE: "NO EVALUABLE"}


class _Parser(argparse.ArgumentParser):
    def error(self, message):  # argparse sale con 2; aquí 2 significa «una foto falló», y el mal uso es 1
        self.print_usage(sys.stderr)
        print(f"{self.prog}: error: {message}", file=sys.stderr)
        sys.exit(1)


def _num(x: float):
    return float(x) if np.isfinite(x) else None


def _leer(ruta: str) -> np.ndarray:
    img = cv2.imread(ruta, cv2.IMREAD_UNCHANGED)  # sin convertir: así se ve un PNG de 16 bits y se rechaza
    if img is None:
        raise ImagenInvalida("no se pudo leer (no existe o no es una imagen)")
    return img


def main(argv=None) -> int:
    p = _Parser(prog="python -m golillas", description=__doc__.split("\n\n")[0])
    p.add_argument("fotos", nargs="+", help="una o más fotos")
    p.add_argument("--perfil", metavar="TIPO",
                   help="tipo de golilla de golillas/tipos/*.json: " + ", ".join(tipos_disponibles()))
    p.add_argument("--json", action="store_true", help="una línea JSON por foto")
    a = p.parse_args(sys.argv[1:] if argv is None else argv)
    try:
        insp = Inspector(perfil=a.perfil)
    except ValueError as e:
        p.error(str(e))
    fallas = 0
    for ruta in a.fotos:
        try:
            r = insp.inspeccionar(_leer(ruta))
            salida = dict(archivo=ruta, estado=r.veredicto.value, puntaje=_num(r.puntaje), umbral=_num(r.umbral),
                          razones=r.razones, ms=round(r.ms_total, 1))
        except Exception as e:  # noqa: BLE001 — una foto que falla no detiene el lote; se informa y sale 2
            fallas += 1
            msg = str(e) if isinstance(e, ImagenInvalida) else f"{type(e).__name__}: {e}"
            salida = dict(archivo=ruta, estado=Veredicto.NO_EVALUABLE.value, puntaje=None, umbral=None,
                          razones=[msg], ms=None, error=True)
        if a.json:
            print(json.dumps(salida, ensure_ascii=False))
            continue
        est = Veredicto(salida["estado"])
        if salida.get("error"):
            print(f"{ruta}: {salida['razones'][0]}", file=sys.stderr)
            print(f"{ETIQUETA[est]:<12}  {ruta}  (error de entrada)")
            continue
        print(f"{ETIQUETA[est]:<12}  {ruta}  "
              f"(puntaje {r.puntaje:.1f} / umbral {r.umbral:.1f}, {r.ms_total:.0f} ms)")
        for razon in r.razones:
            print(f"              · {razon}")
    return 2 if fallas else 0


if __name__ == "__main__":
    sys.exit(main())
