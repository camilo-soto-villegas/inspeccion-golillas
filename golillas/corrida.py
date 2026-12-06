"""Metadatos de una corrida: quién la produjo, con qué versiones y en qué equipo (#21).

    from golillas import corrida
    meta = corrida.metadatos(semilla=0, extra={"n_buenas": 500})
    corrida.guardar_json("resultados/e13_metodos.csv", meta)   # escribe resultados/e13_metodos.meta.json

Cada tabla de `resultados/` lleva al lado su `<nombre>.meta.json`, así una cifra se puede rastrear
hasta el commit y el entorno que la produjeron sin depender solo del historial de git.
Solo se registran versiones, hardware y fecha: ninguna ruta local, nombre de equipo ni usuario.
"""

from __future__ import annotations

import json
import platform
import subprocess
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

from . import __version__

LIBRERIAS = ("numpy", "opencv-python-headless", "scikit-learn", "scipy", "torch", "anomalib")


def _commit() -> dict:
    """Commit del código y si había cambios sin guardar; None si no es un repo de git."""
    raiz = Path(__file__).resolve().parents[1]
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=raiz, capture_output=True, text=True,
                             timeout=10, check=True).stdout.strip()
        sucio = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=raiz,
                                    capture_output=True, text=True, timeout=10, check=True).stdout.strip())
        return {"commit": sha, "commit_sucio": sucio}
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "commit_sucio": None}


def _versiones() -> dict:
    out = {}
    for nombre in LIBRERIAS:
        try:
            out[nombre] = metadata.version(nombre)
        except metadata.PackageNotFoundError:
            pass  # no instalada: no se anota
    return out


def _gpu() -> dict:
    """Nombre y versión de CUDA si torch ve una GPU; vacío si no hay torch o no hay GPU."""
    try:
        import torch
        if torch.cuda.is_available():
            return {"gpu": torch.cuda.get_device_name(0), "cuda": torch.version.cuda}
    except Exception:  # sin torch, o un torch roto: la corrida no debe fallar por anotar el hardware
        pass
    return {}


def metadatos(semilla: int | None = None, extra: dict | None = None) -> dict:
    """Diccionario con commit, fecha UTC (ISO), python, librerías, plataforma y GPU (si la hay)."""
    meta = {
        "paquete": f"golillas {__version__}",
        **_commit(),
        "fecha": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "librerias": _versiones(),
        "plataforma": f"{platform.system()} {platform.machine()}",
        "semilla": semilla,
        **_gpu(),
    }
    if extra:
        meta.update(extra)
    return meta


def guardar_json(ruta_csv: str | Path, meta: dict) -> Path:
    """Escribe `<nombre>.meta.json` junto a la tabla (`a/b.csv` -> `a/b.meta.json`) y devuelve su ruta."""
    ruta = Path(ruta_csv).with_suffix(".meta.json")
    ruta.write_text(json.dumps(meta, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return ruta
