import importlib.util
import json
import subprocess
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("metadatos_retro", RAIZ / "scripts" / "metadatos_retro.py")
mr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mr)


def git(cwd, *args):
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=cwd, check=True,
                   capture_output=True)


def repo_temporal(tmp_path):
    git(tmp_path, "init", "-q")
    (tmp_path / "experimentos").mkdir()
    (tmp_path / "resultados").mkdir()
    (tmp_path / "experimentos" / "e13_estado.py").write_text("")
    (tmp_path / "experimentos" / "e15_a.py").write_text("")
    (tmp_path / "experimentos" / "e15_b.py").write_text("")
    (tmp_path / "experimentos" / "e14_tableta_roja.py").write_text("")
    (tmp_path / "resultados" / "e13_metodos.csv").write_text("a\n1\n")
    (tmp_path / "resultados" / "e15_cruce.csv").write_text("a\n1\n")
    (tmp_path / "resultados" / "tableta_roja_metodos.csv").write_text("a\n1\n")
    (tmp_path / "resultados" / "ya.csv").write_text("a\n1\n")
    (tmp_path / "resultados" / "ya.meta.json").write_text('{"propio": 1}\n')
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-qm", "primero")
    (tmp_path / "resultados" / "e13_metodos.csv").write_text("a\n2\n")
    git(tmp_path, "commit", "-qam", "segundo: cambia e13")
    return tmp_path


def test_reconstruye_y_no_sobrescribe(tmp_path):
    raiz = repo_temporal(tmp_path)
    escritos = mr.reconstruir(raiz)
    assert sorted(p.name for p in escritos) == ["e13_metodos.meta.json", "e15_cruce.meta.json",
                                                "tableta_roja_metodos.meta.json"]
    m = json.loads((raiz / "resultados" / "e13_metodos.meta.json").read_text(encoding="utf-8"))
    assert m["reconstruido"] is True
    assert m["mensaje"] == "segundo: cambia e13"
    assert m["experimento"] == "experimentos/e13_estado.py"
    assert len(m["commit"]) == 40 and m["fecha"].startswith("20")
    # el commit es el último que cambió ese CSV, no el último del repo
    m2 = json.loads((raiz / "resultados" / "tableta_roja_metodos.meta.json").read_text(encoding="utf-8"))
    assert m2["mensaje"] == "primero"
    assert m2["experimento"] == "experimentos/e14_tableta_roja.py"
    # prefijo ambiguo (dos scripts e15_*): no se inventa
    assert json.loads((raiz / "resultados" / "e15_cruce.meta.json").read_text(encoding="utf-8"))["experimento"] is None
    # el que ya existía queda intacto
    assert json.loads((raiz / "resultados" / "ya.meta.json").read_text(encoding="utf-8")) == {"propio": 1}
    assert mr.reconstruir(raiz) == []  # idempotente


def test_csv_sin_commit_se_omite(tmp_path):
    raiz = repo_temporal(tmp_path)
    (raiz / "resultados" / "nuevo.csv").write_text("a\n")
    assert all(p.name != "nuevo.meta.json" for p in mr.reconstruir(raiz))
