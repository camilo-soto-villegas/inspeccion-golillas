"""Metadatos retroactivos de `resultados/` (#21).

Las tablas que se produjeron antes de que existiera `golillas.corrida` no tienen su
`<nombre>.meta.json`. Este script les escribe uno reconstruido desde git:

    python scripts/metadatos_retro.py            # recorre resultados/
    python scripts/metadatos_retro.py --seco     # solo muestra lo que escribiría

Cada archivo dice `"reconstruido": true` para que nadie lo confunda con los metadatos que
guarda una corrida nueva (versiones de librerías, semilla, hardware): esos datos no se pueden
recuperar. Lo que sí se sabe es el último commit que cambió el CSV, su fecha y su asunto.
Nunca sobrescribe un `.meta.json` que ya exista.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from golillas import corrida  # noqa: E402

CARPETAS_SCRIPTS = ("experimentos", "scripts")


def ultimo_commit(raiz: Path, ruta: Path) -> dict | None:
    """Último commit que cambió `ruta`: hash, fecha (ISO) y asunto; None si git no lo conoce."""
    rel = ruta.resolve().relative_to(raiz.resolve())
    try:
        out = subprocess.run(["git", "log", "-1", "--format=%H%x1f%cI%x1f%s", "--", str(rel)], cwd=raiz,
                             capture_output=True, text=True, timeout=30, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    if not out:
        return None
    sha, fecha, asunto = out.split("\x1f", 2)
    return {"commit": sha, "fecha": fecha, "mensaje": asunto}


def experimento(raiz: Path, nombre: str) -> str | None:
    """Script que produce la tabla `nombre`, deducido por el prefijo; None si no es único.

    Reglas, en orden: (1) el script se llama igual que la tabla o la tabla empieza por su nombre;
    (2) prefijo `eNN_` o `eNNx_` (e13_metodos -> experimentos/e13_*.py, antes que scripts/);
    (3) el resto del nombre del script
    (e14_tableta_roja -> tableta_roja) es prefijo de la tabla.
    """
    scripts = sorted(p for c in CARPETAS_SCRIPTS if (raiz / c).is_dir() for p in (raiz / c).glob("*.py"))

    def unico(cand: list[Path]) -> str | None:
        return cand[0].relative_to(raiz).as_posix() if len(cand) == 1 else None

    exacto = [p for p in scripts if nombre == p.stem or nombre.startswith(p.stem + "_")]
    if exacto:
        return unico(exacto)
    m = re.match(r"(e\d+[a-z]?)_", nombre)
    if m:
        con_prefijo = [p for p in scripts if p.stem.startswith(m.group(1) + "_")]
        # los experimentos mandan sobre los scripts de apoyo (e13_* -> e13_estado_del_arte, no e13_estados)
        return unico([p for p in con_prefijo if p.parent.name == "experimentos"]) or unico(con_prefijo)
    resto = []
    for p in scripts:
        r = re.match(r"e\d+[a-z]?_(.+)", p.stem)
        if r and (nombre == r.group(1) or nombre.startswith(r.group(1) + "_")):
            resto.append(p)
    return unico(resto)


def reconstruir(raiz: Path, carpeta: str = "resultados", seco: bool = False) -> list[Path]:
    """Escribe el `.meta.json` que falte para cada CSV de `carpeta`; devuelve los escritos."""
    escritos = []
    for csv in sorted((raiz / carpeta).glob("*.csv")):
        if csv.with_suffix(".meta.json").exists():
            continue
        info = ultimo_commit(raiz, csv)
        if info is None:
            print(f"sin commit en git, se omite: {csv.name}")
            continue
        meta = {"reconstruido": True, **info, "experimento": experimento(raiz, csv.stem)}
        if not seco:
            escritos.append(corrida.guardar_json(csv, meta))
        else:
            escritos.append(csv.with_suffix(".meta.json"))
    return escritos


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seco", action="store_true", help="no escribe, solo cuenta")
    a = ap.parse_args()
    out = reconstruir(RAIZ, seco=a.seco)
    print(f"{'por escribir' if a.seco else 'escritos'}: {len(out)}")


if __name__ == "__main__":
    main()
