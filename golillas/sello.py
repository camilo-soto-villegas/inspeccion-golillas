"""Sello de los datasets públicos del ADR 0017: partición y huellas, sin decodificar ninguna imagen.

El sello se arma ANTES de que cualquier programa mire los píxeles de un set de prueba. Solo lee
nombres de archivo, tamaños en bytes y etiquetas (las carpetas en MANTA, el JSON COCO en Roboflow).
Por cada conjunto deja tres CSV en data/sellos/<conjunto>/:

- ajusta.csv y calibra.csv: las buenas de entrenamiento, ordenadas por nombre, barajadas con
  np.random.default_rng(0) y partidas en dos mitades (la primera ajusta y la segunda calibra).
  Las piezas que comparten origen (copias aumentadas de una misma foto en Roboflow) quedan juntas.
- prueba.csv: la partición de prueba del dataset, tal cual viene.

Cada fila trae la ruta relativa, los bytes y la SHA-256 del archivo (y de su máscara, si tiene).
Los CSV van en un commit propio. Después, `cargar` entrega las filas de un grupo y se detiene si
una huella no calza, y `verificar` revisa además que no sobre ni falte ningún archivo.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from golillas.sesion import huella

RAIZ = Path(__file__).resolve().parents[1]
PUBLICO = RAIZ / "data" / "publico"
SELLOS = RAIZ / "data" / "sellos"
SEMILLA = 0
GRUPOS = ("ajusta", "calibra", "prueba")
RESERVA = "reserva"  # buenas de entrenamiento selladas y sin uso (la tableta roja, ADR 0024)
CAMPOS = ("pieza", "grupo", "clase", "defecto", "archivo", "bytes", "sha256",
          "mascara", "mascara_bytes", "mascara_sha256", "origen", "caja")

MANTA = "manta_tiny_mechanics"
MANTA_TIPOS = {  # conteos de distribution.md (figshare), fijados en el ADR 0017
    "red_washer": dict(entrenamiento=578, buenas=148, malas=74),
    "yellow_green_washer": dict(entrenamiento=584, buenas=144, malas=72),
}

# Prueba de la guía (ADR 0024, sección 4): la tableta roja de la MANTA completa, con los conteos de la
# tabla I del artículo; ajustan 289 (como en e13) y calibran 1.000; el resto queda sellado y sin uso.
TABLETA = "manta_red_tablet"
TABLETA_RAIZ = PUBLICO / "manta_completa_red_tablet"
TABLETA_ESPERADO = dict(entrenamiento=2865, buenas=1186, malas=586)
TABLETA_TAMANOS = dict(ajusta=289, calibra=1000)


# ---------------------------------------------------------------- partición
def partir(origenes: list[str], tamanos: dict[str, int], semilla: int = SEMILLA) -> list[str]:
    """Grupo de cada pieza de entrenamiento, en el mismo orden de entrada, con la permutación de `mitades`.

    Los orígenes distintos se ordenan y se barajan con default_rng(semilla); se llenan los grupos de
    `tamanos` en su orden (cada uno hasta cubrir su cuota) y lo que sobra queda en «reserva». Si cada
    pieza es su propio origen, como en MANTA, el primer grupo es exactamente permutation(n)[:cuota].
    """
    unicos = sorted(set(origenes))
    cuenta = Counter(origenes)
    cortes, acumulado = [], 0
    for g, k in tamanos.items():
        acumulado += k
        cortes.append((g, acumulado))
    grupo, acumulado = {}, 0
    for i in np.random.default_rng(semilla).permutation(len(unicos)):
        o = unicos[i]
        grupo[o] = next((g for g, tope in cortes if acumulado < tope), RESERVA)
        acumulado += cuenta[o]
    return [grupo[o] for o in origenes]


def mitades(origenes: list[str], semilla: int = SEMILLA) -> list[str]:
    """«ajusta» o «calibra» para cada pieza de entrenamiento, en el mismo orden de entrada.

    Los orígenes distintos se ordenan, se barajan con default_rng(semilla) y se asignan a «ajusta»
    hasta cubrir la mitad de las piezas (redondeando hacia arriba); el resto calibra. Si cada pieza
    es su propio origen, como en MANTA, queda exacto: ajustan las de permutation(n)[:n/2].
    """
    mitad = -(-len(origenes) // 2)
    return partir(origenes, dict(ajusta=mitad, calibra=len(origenes)), semilla)


# ---------------------------------------------------------------- MANTA Tiny
def piezas_manta(tipo: str, raiz: Path = PUBLICO / MANTA, familia: str | None = "mechanics") -> list[dict]:
    """Las piezas de una golilla de MANTA Tiny, leyendo solo carpetas y nombres de archivo.

    Cada PNG es una pieza con sus 5 vistas. Entrenamiento: train/good. Prueba: test/<defecto>, con
    «good» como buena y la máscara de cada mala en ground_truth/<defecto>/<mismo nombre>.
    """
    raiz = Path(raiz)
    base = raiz / familia / tipo if familia else raiz / tipo  # la MANTA completa no trae la carpeta de familia

    def pngs(carpeta: Path) -> list[Path]:
        return sorted((p for p in carpeta.iterdir() if p.is_file() and p.suffix == ".png"), key=lambda p: p.name)

    def rel(p: Path) -> str:
        return p.relative_to(raiz).as_posix()

    filas = [dict(pieza=p.stem, particion="entrenamiento", clase="buena", defecto="ninguno",
                  archivo=rel(p), mascara="", origen=p.stem, caja="") for p in pngs(base / "train" / "good")]
    for d in sorted((q for q in (base / "test").iterdir() if q.is_dir()), key=lambda q: q.name):
        mala = d.name != "good"
        for p in pngs(d):
            m = base / "ground_truth" / d.name / p.name
            if mala and not m.is_file():
                raise FileNotFoundError(f"{rel(p)}: falta su máscara en ground_truth/{d.name}/")
            filas.append(dict(pieza=p.stem, particion="prueba", clase="mala" if mala else "buena",
                              defecto=d.name if mala else "ninguno", archivo=rel(p),
                              mascara=rel(m) if mala else "", origen=p.stem, caja=""))
    return filas


def sellar_manta(tipo: str, raiz: Path = PUBLICO / MANTA, destino: Path = SELLOS,
                 esperado: dict | None = None) -> dict[str, int]:
    """Sella una golilla de MANTA Tiny. Se detiene si los conteos no calzan con distribution.md."""
    filas = piezas_manta(tipo, raiz)
    esperado = esperado or MANTA_TIPOS[tipo]
    real = dict(entrenamiento=sum(f["particion"] == "entrenamiento" for f in filas),
                buenas=sum(f["particion"] == "prueba" and f["clase"] == "buena" for f in filas),
                malas=sum(f["particion"] == "prueba" and f["clase"] == "mala" for f in filas))
    if real != esperado:
        raise ValueError(f"{tipo}: los conteos {real} no calzan con los publicados {esperado}")
    return sellar(f"manta_{tipo}", filas, raiz, destino)


def sellar_tableta(raiz: Path = TABLETA_RAIZ, destino: Path = SELLOS) -> dict[str, int]:
    """Sella la tableta roja de la MANTA completa (ADR 0024): 289 ajustan, 1.000 calibran y el resto, reserva."""
    filas = piezas_manta("red_tablet", raiz, familia=None)
    real = dict(entrenamiento=sum(f["particion"] == "entrenamiento" for f in filas),
                buenas=sum(f["particion"] == "prueba" and f["clase"] == "buena" for f in filas),
                malas=sum(f["particion"] == "prueba" and f["clase"] == "mala" for f in filas))
    if real != TABLETA_ESPERADO:
        raise ValueError(f"red_tablet: los conteos {real} no calzan con la tabla I {TABLETA_ESPERADO}")
    return sellar(TABLETA, filas, raiz, destino, tamanos=TABLETA_TAMANOS)


# ---------------------------------------------------------------- Roboflow
ROBOFLOW = {  # clase que cuenta como buena en cada set (ADR 0017)
    "roboflow_saksit_metal_washer": dict(formato="coco", buena="good"),
    "roboflow_renuka_washer_defect": dict(formato="coco", buena="No Defect"),
    "roboflow_washer_classifier": dict(formato="carpetas", buena="washer_ok"),
}
PARTICION = {"train": "entrenamiento", "valid": "entrenamiento", "test": "prueba"}
REGLA = dict(entrenamiento=66, buenas=20, malas=20)  # regla de tamaño del ADR 0017, fijada antes de contar


def piezas_roboflow(nombre: str, raiz: Path | None = None) -> list[dict]:
    """Las piezas de un set de Roboflow, leyendo solo el JSON COCO o los nombres de carpeta.

    Cada foto trae una sola golilla, así que la pieza es la foto: es mala si tiene alguna caja de
    defecto y buena si todas sus cajas son de la clase buena; una foto sin cajas queda fuera. Las
    malas de train y valid no se usan (el N0 v2 calibra solo con buenas). El origen es el nombre
    antes de «.rf.», que junta las copias aumentadas de una foto (aquí no hay: las versiones
    exportadas no tienen aumentos, y los nombres repetidos son fotos distintas con el mismo nombre).
    """
    cfg, raiz = ROBOFLOW[nombre], Path(raiz or PUBLICO / nombre)
    filas = []
    for split, particion in PARTICION.items():
        if cfg["formato"] == "coco":
            coco = json.loads((raiz / split / "_annotations.coco.json").read_text(encoding="utf-8"))
            cats = {c["id"]: c["name"] for c in coco["categories"]}
            clases: dict[int, set[str]] = {i["id"]: set() for i in coco["images"]}
            for a in coco["annotations"]:
                clases[a["image_id"]].add(cats[a["category_id"]])
            fotos = [(i["file_name"], clases[i["id"]]) for i in coco["images"]]
        else:
            fotos = [(f"{c.name}/{p.name}", {c.name}) for c in sorted((raiz / split).iterdir()) if c.is_dir()
                     for p in sorted(c.iterdir()) if p.is_file()]
        for archivo, cl in sorted(fotos):
            if not cl:
                continue
            defectos = sorted(cl - {cfg["buena"]})
            mala = bool(defectos)
            if mala and particion == "entrenamiento":
                continue
            nombre_foto = Path(archivo).name
            filas.append(dict(pieza=Path(split, archivo).with_suffix("").as_posix(), particion=particion,
                              clase="mala" if mala else "buena", defecto="+".join(defectos) or "ninguno",
                              archivo=f"{split}/{archivo}", mascara="",
                              origen=nombre_foto.split(".rf.")[0], caja=""))
    return filas


def regla_tamano(filas: list[dict]) -> dict:
    """Conteos de la regla de tamaño y si el set la pasa (entonces decide; si no, solo informa)."""
    n = dict(entrenamiento=sum(f["particion"] == "entrenamiento" for f in filas),
             buenas=sum(f["particion"] == "prueba" and f["clase"] == "buena" for f in filas),
             malas=sum(f["particion"] == "prueba" and f["clase"] == "mala" for f in filas))
    return dict(n, decide=all(n[k] >= v for k, v in REGLA.items()))


def sellar_roboflow(nombre: str, raiz: Path | None = None, destino: Path = SELLOS) -> dict[str, int]:
    return sellar(nombre, piezas_roboflow(nombre, raiz), Path(raiz or PUBLICO / nombre), destino)


# ---------------------------------------------------------------- sello genérico
def sellar(conjunto: str, filas: list[dict], raiz: Path, destino: Path = SELLOS,
           semilla: int = SEMILLA, tamanos: dict[str, int] | None = None) -> dict[str, int]:
    """Parte las buenas de entrenamiento en ajusta y calibra y escribe un CSV por grupo con las huellas.

    Sin `tamanos`, en mitades; con `tamanos` (p. ej. 289 y 1.000), lo que sobra va a «reserva».

    `filas` trae pieza, particion («entrenamiento» o «prueba»), clase, defecto, archivo y mascara
    (rutas relativas a `raiz`), origen y caja. Solo buenas pueden ajustar o calibrar.
    """
    raiz, carpeta = Path(raiz), Path(destino) / conjunto
    if carpeta.exists() and any(carpeta.iterdir()):
        raise FileExistsError(f"{conjunto}: ya hay un sello; no se vuelve a sellar")
    repetidas = [p for p, n in Counter(f["pieza"] for f in filas).items() if n > 1]
    if repetidas:
        raise ValueError(f"{conjunto}: piezas repetidas {repetidas[:5]}")
    entrenamiento = [f for f in filas if f["particion"] == "entrenamiento"]
    if any(f["clase"] != "buena" for f in entrenamiento):
        raise ValueError(f"{conjunto}: solo las buenas ajustan y calibran")
    if any(f["particion"] not in ("entrenamiento", "prueba") for f in filas):
        raise ValueError(f"{conjunto}: partición desconocida")
    origenes = [f["origen"] for f in entrenamiento]
    reparto = mitades(origenes, semilla) if tamanos is None else partir(origenes, tamanos, semilla)
    grupos = dict(zip((f["pieza"] for f in entrenamiento), reparto))

    huellas: dict[str, tuple[int, str]] = {}  # un archivo puede tener varias piezas (cajas de Roboflow)

    def bytes_y_huella(rel: str) -> tuple[int | str, str]:
        if not rel:
            return "", ""
        if rel not in huellas:
            ruta = raiz / rel
            huellas[rel] = (ruta.stat().st_size, huella(ruta))  # lee bytes, no decodifica
        return huellas[rel]

    salida = {g: [] for g in GRUPOS} | ({RESERVA: []} if RESERVA in reparto else {})
    for f in filas:
        g = grupos.get(f["pieza"], "prueba")
        b, h = bytes_y_huella(f["archivo"])
        mb, mh = bytes_y_huella(f.get("mascara", ""))
        salida[g].append(dict(pieza=f["pieza"], grupo=g, clase=f["clase"], defecto=f["defecto"],
                              archivo=f["archivo"], bytes=b, sha256=h, mascara=f.get("mascara", ""),
                              mascara_bytes=mb, mascara_sha256=mh, origen=f["origen"], caja=f.get("caja", "")))
    carpeta.mkdir(parents=True, exist_ok=True)
    for g, r in salida.items():
        with open(carpeta / f"{g}.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, CAMPOS, lineterminator="\n")
            w.writeheader()
            w.writerows(r)
    return {g: len(r) for g, r in salida.items()}


def leer(conjunto: str, grupo: str, destino: Path = SELLOS) -> list[dict]:
    with open(Path(destino) / conjunto / f"{grupo}.csv", newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def cargar(conjunto: str, grupo: str, raiz: Path, destino: Path = SELLOS) -> list[dict]:
    """Filas selladas de un grupo, con `ruta` (y `ruta_mascara`). Se detiene si un archivo cambió."""
    raiz, vistos = Path(raiz), {}
    filas = leer(conjunto, grupo, destino)
    for r in filas:
        for campo, b, h in (("archivo", "bytes", "sha256"), ("mascara", "mascara_bytes", "mascara_sha256")):
            if not r[campo]:
                continue
            ruta = raiz / r[campo]
            if r[campo] not in vistos:
                if not ruta.is_file() or ruta.stat().st_size != int(r[b]) or huella(ruta) != r[h]:
                    raise ValueError(f"{conjunto}/{grupo}: {r[campo]} no calza con el sello")
                vistos[r[campo]] = True
            r["ruta" if campo == "archivo" else "ruta_mascara"] = ruta
    return filas


def grupos_de(conjunto: str, destino: Path = SELLOS) -> tuple[str, ...]:
    """Los grupos sellados de un conjunto: los tres de siempre y «reserva» si existe."""
    return GRUPOS + ((RESERVA,) if (Path(destino) / conjunto / f"{RESERVA}.csv").is_file() else ())


def verificar(conjunto: str, raiz: Path, carpetas: list[str] | None = None, destino: Path = SELLOS) -> dict[str, int]:
    """Comprueba las huellas de los tres grupos y, si se dan `carpetas`, que en ellas no sobre ni falte nada."""
    raiz = Path(raiz)
    n = {g: len(cargar(conjunto, g, raiz, destino)) for g in grupos_de(conjunto, destino)}
    if carpetas is None:
        return n
    selladas = {r[c] for g in grupos_de(conjunto, destino) for r in leer(conjunto, g, destino)
                for c in ("archivo", "mascara") if r[c]}
    hay = {p.relative_to(raiz).as_posix() for c in carpetas for p in (raiz / c).rglob("*")
           if p.is_file() and p.name != ".DS_Store"}
    if hay != selladas:
        sobran, faltan = sorted(hay - selladas), sorted(selladas - hay)
        raise ValueError(f"{conjunto}: sobran {len(sobran)} {sobran[:3]} y faltan {len(faltan)} {faltan[:3]}")
    return n
