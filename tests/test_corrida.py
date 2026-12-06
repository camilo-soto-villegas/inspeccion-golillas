import json

from golillas import __version__, corrida


def test_metadatos_basicos():
    m = corrida.metadatos(semilla=7, extra={"n": 3})
    assert m["semilla"] == 7 and m["n"] == 3
    assert m["paquete"] == f"golillas {__version__}"
    assert "numpy" in m["librerias"] and m["python"]
    assert m["fecha"].endswith("+00:00")
    assert "/Users/" not in json.dumps(m)  # ninguna ruta local


def test_guardar_json_al_lado(tmp_path):
    ruta = corrida.guardar_json(tmp_path / "tabla.csv", {"a": 1})
    assert ruta == tmp_path / "tabla.meta.json"
    assert json.loads(ruta.read_text(encoding="utf-8")) == {"a": 1}
