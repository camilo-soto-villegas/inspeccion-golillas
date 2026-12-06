"""Paleta del repo (experimentos/comun.py) y carpeta de figuras, para los scripts que dibujan (#32).

Antes los scripts v7 y `plan_muestreo.py` la copiaban o cargaban un script desde otro para obtenerla.
"""

from .datos import RAIZ

FIG = RAIZ / "docs" / "figuras"

# azul = curva, naranja = destacado, gris = datos
AZUL, NARANJA, AQUA, AMARILLO, GRIS = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#b4b2a9"
TINTA, TINTA2, GRILLA, EJE, SUPERFICIE = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7", "#fcfcfb"
