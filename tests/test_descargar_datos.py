"""#34: descargar() con un tar chico fabricado y una URL file://; sin red."""

import importlib.util
import io
import tarfile
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("descargar_datos", RAIZ / "scripts" / "descargar_datos.py")
dd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dd)

CONTENIDO = {"a/uno.txt": b"uno", "a/dos.txt": b"dos", "b/tres.txt": b"tres"}


def hacer_tar(ruta: Path, contenido: dict) -> None:
    with tarfile.open(ruta, "w:gz") as t:
        for nombre, datos in contenido.items():
            info = tarfile.TarInfo(nombre)
            info.size = len(datos)
            t.addfile(info, io.BytesIO(datos))


@pytest.fixture
def fuente(tmp_path, monkeypatch):
    """Una fuente falsa cuya huella de árbol corresponde a CONTENIDO."""
    bueno = tmp_path / "origen_bueno.tar.gz"
    hacer_tar(bueno, CONTENIDO)
    sano = tmp_path / "sano"
    with tarfile.open(bueno) as t:
        t.extractall(sano, filter="data")
    arbol, n = dd.huella_arbol(sano)
    monkeypatch.setattr(dd, "DESTINO", tmp_path / "publico")

    def fijar(archivo: Path):
        monkeypatch.setitem(dd.FUENTES, "falsa", dict(
            url=archivo.as_uri(), bytes=archivo.stat().st_size, sha256=dd.huella(archivo), licencia="prueba",
            fuente="-", formato="tar.gz", archivos=n, arbol_sha256=arbol))
    return bueno, fijar


def test_descarga_buena_verifica_el_arbol_y_no_deja_el_archivo(fuente):
    bueno, fijar = fuente
    fijar(bueno)
    carpeta = dd.descargar("falsa")
    assert (carpeta / "a" / "uno.txt").read_bytes() == b"uno"
    assert not list(dd.DESTINO.glob("*.tar.gz*"))


def test_forzar_borra_lo_viejo_antes_de_extraer(fuente):
    bueno, fijar = fuente
    fijar(bueno)
    carpeta = dd.descargar("falsa")
    (carpeta / "viejo.txt").write_bytes(b"sobra")
    dd.descargar("falsa", forzar=True)
    assert not (carpeta / "viejo.txt").exists()


def test_un_archivo_de_mas_en_el_tar_hace_fallar_forzar(fuente, tmp_path):
    bueno, fijar = fuente
    fijar(bueno)
    dd.descargar("falsa")
    con_extra = tmp_path / "con_extra.tar.gz"
    hacer_tar(con_extra, {**CONTENIDO, "c/de_mas.txt": b"intruso"})
    fijar(con_extra)  # el archivo comprimido calza con lo fijado, pero el árbol trae uno de más
    dd.FUENTES["falsa"]["arbol_sha256"] = dd.huella_arbol(tmp_path / "sano")[0]
    dd.FUENTES["falsa"]["archivos"] = len(CONTENIDO)
    with pytest.raises(SystemExit, match="No calza"):
        dd.descargar("falsa", forzar=True)
    assert not (dd.DESTINO / "falsa").exists()  # el árbol malo no queda a medias


def test_huella_distinta_borra_el_temporal(fuente):
    bueno, fijar = fuente
    fijar(bueno)
    dd.FUENTES["falsa"]["sha256"] = "0" * 64
    with pytest.raises(SystemExit, match="huella distinta"):
        dd.descargar("falsa")
    assert not list(dd.DESTINO.glob("*"))


def test_conservar_descarta_lo_que_el_sello_borro(fuente, tmp_path):
    bueno, fijar = fuente
    fijar(bueno)
    dd.FUENTES["falsa"]["conservar"] = ["a"]
    dd.FUENTES["falsa"]["arbol_sha256"] = None  # solo se prueba el recorte
    carpeta = dd.descargar("falsa")
    assert sorted(p.relative_to(carpeta).as_posix() for p in carpeta.rglob("*.txt")) == ["a/dos.txt", "a/uno.txt"]
