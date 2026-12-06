"""#30: la CLI como la usaría un supervisor de línea: por subprocess, mirando código de salida y JSON."""

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

RAIZ = Path(__file__).resolve().parents[1]
BUENA = RAIZ / "data" / "real" / "buenas" / "b01.jpg"


def correr(*args):
    return subprocess.run([sys.executable, "-m", "golillas", *map(str, args)], cwd=RAIZ, capture_output=True,
                          text=True, timeout=120)


def lineas(r):
    return [json.loads(x) for x in r.stdout.splitlines()]


def test_archivo_inexistente_sale_con_2(tmp_path):
    r = correr("--json", tmp_path / "no_existe.jpg")
    assert r.returncode == 2
    (j,) = lineas(r)
    assert j["estado"] == "NO_EVALUABLE" and j["error"] and j["puntaje"] is None


def test_sin_fotos_es_error_de_uso():
    assert correr().returncode == 1


def test_perfil_desconocido_es_error_de_uso():
    r = correr("--perfil", "no_existe", BUENA)
    assert r.returncode == 1 and "perfil desconocido" in r.stderr


def test_perfil_donde_la_clasica_no_aplica_es_error_de_uso():
    assert correr("--perfil", "kaggle", BUENA).returncode == 1


def test_cuadro_negro_es_sin_pieza(tmp_path):
    ruta = tmp_path / "negro.png"
    cv2.imwrite(str(ruta), np.zeros((480, 640, 3), np.uint8))
    r = correr("--json", ruta)
    assert r.returncode == 0
    (j,) = lineas(r)
    assert j["estado"] == "SIN_PIEZA"


def test_cuadro_blanco_es_sin_pieza(tmp_path):
    ruta = tmp_path / "blanco.png"
    cv2.imwrite(str(ruta), np.full((480, 640, 3), 255, np.uint8))
    assert lineas(correr("--json", ruta))[0]["estado"] == "SIN_PIEZA"


def test_foto_buena_se_aprueba():
    r = correr("--json", BUENA)
    assert r.returncode == 0
    (j,) = lineas(r)
    assert j["estado"] == "APROBADA" and j["razones"] == []
    assert set(j) == {"archivo", "estado", "puntaje", "umbral", "razones", "ms"}


def test_salida_de_texto_para_personas():
    r = correr(BUENA)
    assert r.returncode == 0 and r.stdout.startswith("APROBADA")


def test_una_ilegible_entre_buenas_inspecciona_las_demas_y_sale_2(tmp_path):
    mala = tmp_path / "corrupta.jpg"
    mala.write_bytes(b"no soy una imagen")
    r = correr("--json", mala, BUENA)
    assert r.returncode == 2
    assert [j["estado"] for j in lineas(r)] == ["NO_EVALUABLE", "APROBADA"]


@pytest.mark.parametrize("img, texto", [
    (np.zeros((8, 8, 3), np.uint8), "mínimo"),
    (np.zeros((480, 640), np.uint16), "uint8"),
])
def test_imagen_invalida_no_cae(tmp_path, img, texto):
    ruta = tmp_path / "x.png"
    cv2.imwrite(str(ruta), img)
    r = correr("--json", ruta)
    assert r.returncode == 2
    (j,) = lineas(r)
    assert j["error"] and texto in j["razones"][0]


def test_imagen_0x0_en_la_api_lanza_imagen_invalida():
    from golillas.inspector import ImagenInvalida, Inspector
    with pytest.raises(ImagenInvalida):
        Inspector().inspeccionar(np.zeros((0, 0, 3), np.uint8))


def test_pieza_de_otro_tamano_queda_no_evaluable(tmp_path):
    img = cv2.imread(str(BUENA))
    chica = cv2.resize(img, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)  # radio ≈ 25 px: fuera de ±25 %
    ruta = tmp_path / "chica.png"
    cv2.imwrite(str(ruta), chica)
    (j,) = lineas(correr("--json", ruta))
    assert j["estado"] == "NO_EVALUABLE" and "fuera del rango calibrado" in j["razones"][0]


def test_perfil_deshace_la_polaridad_y_la_escala_del_tipo(tmp_path):
    # la foto buena, ampliada a radio ≈ 112 px y con la polaridad invertida, es «de otro tipo»: sin perfil queda
    # fuera del dominio y con el perfil de ese tipo vuelve a medirse y a aprobarse
    img = cv2.imread(str(BUENA))
    otra = 255 - cv2.resize(img, None, fx=2.25, fy=2.25, interpolation=cv2.INTER_CUBIC)
    ruta = tmp_path / "otro_tipo.png"
    cv2.imwrite(str(ruta), otra)
    assert lineas(correr("--json", ruta))[0]["estado"] == "NO_EVALUABLE"
    (j,) = lineas(correr("--json", "--perfil", "manta_red_washer", ruta))
    assert j["estado"] == "APROBADA"


# --- #32: la misma CLI llamada en proceso, para que cuente en la cobertura -------------------------------------------

def _main(*args):
    from golillas.__main__ import main

    return main([str(a) for a in args])


def test_en_proceso_foto_buena_json(capsys):
    assert _main("--json", BUENA) == 0
    (j,) = [json.loads(x) for x in capsys.readouterr().out.splitlines()]
    assert j["estado"] == "APROBADA" and j["razones"] == [] and j["umbral"] is not None


def test_en_proceso_salida_de_texto_y_razones(capsys, tmp_path):
    assert _main(BUENA) == 0
    out = capsys.readouterr().out
    assert out.startswith("APROBADA") and "puntaje" in out and "umbral" in out
    ruta = tmp_path / "blanco.png"
    cv2.imwrite(str(ruta), np.full((480, 640, 3), 255, np.uint8))
    assert _main(ruta) == 0
    assert capsys.readouterr().out.startswith("SIN PIEZA")


def test_en_proceso_archivo_inexistente_sale_con_2_y_avisa_por_stderr(capsys, tmp_path):
    assert _main(tmp_path / "no_existe.jpg") == 2
    cap = capsys.readouterr()
    assert "no se pudo leer" in cap.err and "NO EVALUABLE" in cap.out and "error de entrada" in cap.out


def test_en_proceso_json_de_un_error_y_lote_mixto(capsys, tmp_path):
    corrupta = tmp_path / "corrupta.jpg"
    corrupta.write_bytes(b"no soy una imagen")
    assert _main("--json", corrupta, BUENA) == 2
    js = [json.loads(x) for x in capsys.readouterr().out.splitlines()]
    assert [j["estado"] for j in js] == ["NO_EVALUABLE", "APROBADA"] and js[0]["error"] and js[0]["puntaje"] is None


def test_en_proceso_imagen_de_16_bits_y_demasiado_chica_no_caen(capsys, tmp_path):
    a, b = tmp_path / "a.png", tmp_path / "b.png"
    cv2.imwrite(str(a), np.zeros((480, 640), np.uint16))
    cv2.imwrite(str(b), np.zeros((8, 8, 3), np.uint8))
    assert _main("--json", a, b) == 2
    js = [json.loads(x) for x in capsys.readouterr().out.splitlines()]
    assert all(j["error"] for j in js) and "uint8" in js[0]["razones"][0] and "mínimo" in js[1]["razones"][0]


def test_en_proceso_mal_uso_sale_con_1(capsys):
    with pytest.raises(SystemExit) as e:
        _main()
    assert e.value.code == 1
    with pytest.raises(SystemExit) as e:
        _main("--perfil", "no_existe", BUENA)
    assert e.value.code == 1 and "perfil desconocido" in capsys.readouterr().err


def test_en_proceso_con_perfil_del_tipo(capsys):
    assert _main("--json", "--perfil", "manta_red_washer", BUENA) in (0, 2)
    assert json.loads(capsys.readouterr().out.splitlines()[0])["estado"] in {"APROBADA", "RETIRAR", "NO_EVALUABLE",
                                                                              "SIN_PIEZA"}


def test_en_proceso_sin_argv_usa_sys_argv(capsys, monkeypatch):
    from golillas.__main__ import main

    monkeypatch.setattr(sys, "argv", ["golillas", "--json", str(BUENA)])
    assert main() == 0
    assert json.loads(capsys.readouterr().out)["estado"] == "APROBADA"
