"""Pruebas del método `forma` (#14, ADR 0027): silueta global, genérico, solo con el sintético."""

import time

import cv2
import numpy as np
import pytest

from golillas import sintetico
from golillas.conjuntos import Pieza
from golillas.metodos import FAMILIA, crear
from golillas.metodos.forma import NOMBRES, Forma, rasgos_vista, silueta
from golillas.metricas import auc

D = dict(zip(NOMBRES, range(len(NOMBRES))))


def _recorte(s, lado=256):
    x0 = min(max(int(round(s.cx)) - lado // 2, 0), sintetico.ANCHO - lado)
    y0 = min(max(int(round(s.cy)) - lado // 2, 0), sintetico.ALTO - lado)
    return s.imagen[y0:y0 + lado, x0:x0 + lado]


def _piezas(n, semilla, defecto="ninguno"):
    return [Pieza(f"{defecto}{i}", [_recorte(sintetico.generar(semilla * 100000 + i, defecto))],
                  defecto != "ninguno", defecto, "x") for i in range(n)]


def _disco(radio=50, fondo=200, pieza=90, lado=256, centro=(128, 128)):
    img = np.full((lado, lado, 3), fondo, np.uint8)
    cv2.circle(img, centro, radio, (pieza,) * 3, -1)
    return img


def _rect(w=80, h=40, fondo=200, pieza=90, lado=256, angulo=0.0):
    img = np.full((lado, lado, 3), fondo, np.uint8)
    caja = cv2.boxPoints(((lado / 2, lado / 2), (w, h), angulo)).astype(np.int32)
    cv2.fillConvexPoly(img, caja, (pieza,) * 3)
    return img


def test_esta_registrado_y_se_crea_con_la_interfaz_comun():
    assert FAMILIA["forma"] == "clasica"
    assert isinstance(crear("forma", None), Forma)
    assert len(NOMBRES) == 15


def test_descriptores_de_un_disco_tienen_valores_conocidos():
    x = rasgos_vista(_disco(50))
    assert x[D["log_area"]] == pytest.approx(np.log(np.pi * 50**2), abs=0.02)
    assert x[D["circularidad"]] == pytest.approx(0.91, abs=0.03)  # círculo digital: 4πA/P² con perímetro de píxeles
    assert x[D["solidez"]] == pytest.approx(1.0, abs=0.01)
    assert x[D["extension"]] == pytest.approx(np.pi / 4, abs=0.02)  # disco / cuadrado que lo encierra
    assert x[D["excentricidad"]] < 0.05
    assert x[D["log_eje_mayor"]] == pytest.approx(np.log(100), abs=0.02)  # eje de la elipse equivalente = diámetro
    assert x[D["log_eje_mayor"]] == pytest.approx(x[D["log_eje_menor"]], abs=0.03)


def test_descriptores_de_un_rectangulo_tienen_valores_conocidos():
    x = rasgos_vista(_rect(80, 40))
    assert x[D["solidez"]] == pytest.approx(1.0, abs=0.01) and x[D["extension"]] == pytest.approx(1.0, abs=0.02)
    assert x[D["excentricidad"]] == pytest.approx(np.sqrt(1 - 0.25), abs=0.01)  # varianzas w²/12 contra h²/12
    assert x[D["circularidad"]] == pytest.approx(4 * np.pi * 3200 / 240**2, abs=0.03)
    assert x[D["log_eje_mayor"]] - x[D["log_eje_menor"]] == pytest.approx(np.log(2), abs=0.03)


def test_invariante_a_la_posicion_la_rotacion_y_la_polaridad():
    """Los 10 primeros descriptores (hasta Hu 2) no cambian; Hu 3 a 7 de un rectángulo valen ≈ 0 y solo son ruido."""
    base = rasgos_vista(_rect(80, 40, angulo=0.0))[:10]
    movida = rasgos_vista(np.roll(_rect(80, 40), (30, -40), axis=(0, 1)))[:10]
    invertida = rasgos_vista(255 - _rect(80, 40))[:10]  # pieza clara sobre fondo oscuro
    girada = rasgos_vista(_rect(80, 40, angulo=37.0))[:10]
    assert np.abs(movida - base).max() < 1e-9
    assert np.abs(invertida - base).max() < 0.05
    assert np.abs(girada - base).max() < 0.08


def test_la_polaridad_la_decide_el_borde_de_la_imagen():
    clara = _disco(40, fondo=40, pieza=220)
    oscura = _disco(40, fondo=220, pieza=40)
    for img in (clara, oscura):
        m = silueta(img)
        assert m is not None and m[128, 128] == 1 and m[5, 5] == 0
        assert m.sum() == pytest.approx(np.pi * 40**2, rel=0.03)


def test_vistas_que_no_miden_devuelven_none():
    assert silueta(np.full((256, 256, 3), 255, np.uint8)) is None  # vacía
    assert silueta(_disco(50, centro=(20, 128))) is None  # tocando el borde: cortada
    assert silueta(np.zeros((8, 8, 3), np.uint8)) is None  # demasiado chica
    assert silueta(np.zeros((256, 256), np.uint16)) is None  # no es uint8
    assert rasgos_vista(np.full((256, 256, 3), 255, np.uint8)) is None


def test_el_agujero_no_cuenta_la_silueta_se_rellena():
    img = _disco(50)
    cv2.circle(img, (128, 128), 18, (200,) * 3, -1)
    m = silueta(img)
    assert m[128, 128] == 1 and m.sum() == pytest.approx(np.pi * 50**2, rel=0.03)


def test_tableta_sin_agujero_una_muesca_sube_el_puntaje():
    """Genérico: una tableta (rectángulo con esquinas) sin agujero; la mordida se detecta por la silueta."""
    rng = np.random.default_rng(0)

    def tableta(mordida=False):
        w, h = rng.uniform(76, 84), rng.uniform(38, 42)
        ang = float(rng.uniform(0, 180))
        img = _rect(int(w), int(h), fondo=int(rng.integers(190, 215)), pieza=int(rng.integers(70, 110)), angulo=ang)
        if mordida:  # un mordisco en el borde del lado corto, siguiendo el giro de la tableta
            r = np.deg2rad(ang)
            cv2.circle(img, (int(128 + (w / 2 - 2) * np.cos(r)), int(128 + (w / 2 - 2) * np.sin(r))), 9, (200,) * 3, -1)
        return Pieza("t", [img], mordida, "mordida" if mordida else "ninguno", "x")

    m = Forma().ajustar([tableta() for _ in range(60)])
    buenas = m.puntajes_vistas([tableta() for _ in range(30)])[:, 0]
    malas = m.puntajes_vistas([tableta(True) for _ in range(30)])[:, 0]
    assert np.isfinite(buenas).all() and auc(np.r_[np.ones(30, bool), np.zeros(30, bool)], np.r_[malas, buenas]) > 0.95


def test_un_modelo_por_posicion_de_vista():
    """Dos vistas con otra forma «normal» cada una: lo normal de una vista es raro en la otra."""
    rng = np.random.default_rng(1)

    def par(w1, h1, w2, h2):
        return Pieza("p", [_rect(int(w1 + rng.normal(0, 1)), int(h1 + rng.normal(0, 1))),
                           _rect(int(w2 + rng.normal(0, 1)), int(h2 + rng.normal(0, 1)))], False, "ninguno", "x")

    m = Forma().ajustar([par(80, 40, 60, 60) for _ in range(40)])
    S = m.puntajes_vistas([par(80, 40, 60, 60), par(60, 60, 80, 40)])
    assert S.shape == (2, 2)
    assert S[0].max() < S[1].max() / 10  # la segunda pieza trae las dos vistas cambiadas de lugar
    assert set(m.mod) == {0, 1} and m.info["vistas_usadas"] == [0, 1]


def test_vista_sin_medir_es_infinito_y_las_demas_se_puntuan():
    rng = np.random.default_rng(2)
    blanca = np.full((256, 256, 3), 255, np.uint8)
    aj = [Pieza("b", [_rect(int(80 + rng.normal(0, 1)), 40), _rect(60, int(40 + rng.normal(0, 1)))], False, "n", "x")
          for _ in range(30)]
    m = Forma().ajustar(aj)
    S = m.puntajes_vistas([Pieza("x", [blanca, _rect(60, 40)], True, "x", "x")])
    assert np.isinf(S[0, 0]) and np.isfinite(S[0, 1])


def test_una_vista_que_no_se_puede_aprender_puntua_infinito_y_si_ninguna_se_puede_falla():
    rng = np.random.default_rng(3)
    blanca = np.full((256, 256, 3), 255, np.uint8)
    aj = [Pieza("b", [blanca, _rect(int(80 + rng.normal(0, 1)), 40)], False, "n", "x") for _ in range(20)]
    m = Forma().ajustar(aj)
    assert set(m.mod) == {1} and m.sin_medir == 20
    assert np.isinf(m.puntajes_vistas(aj[:1])[0, 0])
    with pytest.raises(ValueError, match="ninguna vista"):
        Forma().ajustar([Pieza("b", [blanca], False, "n", "x") for _ in range(20)])


def test_vistas_pedidas_y_una_pieza():
    rng = np.random.default_rng(4)
    aj = [Pieza("b", [_rect(int(80 + rng.normal(0, 1)), 40), _rect(60, 40)], False, "n", "x") for _ in range(20)]
    m = Forma(vistas=(1,)).ajustar(aj)
    assert m.puntajes_vistas(aj[:3]).shape == (3, 1)
    assert np.isfinite(m.una_pieza(aj[0]))


def test_el_sintetico_rapido_ve_la_silueta_rota_y_no_la_superficie():
    aj = _piezas(60, 31)
    m = Forma().ajustar(aj)
    assert m.sin_medir == 0
    Sb = m.puntajes_vistas(_piezas(60, 32)).max(1)
    assert np.isfinite(Sb).all()
    y = np.r_[np.ones(40, bool), np.zeros(60, bool)]

    def a(defecto):
        return auc(y, np.r_[m.puntajes_vistas(_piezas(40, 33, defecto)).max(1), Sb])

    assert a("muesca_exterior") > 0.95 and a("deformada") > 0.95 and a("mordida_exterior") > 0.95
    assert a("raya_fina") < 0.7  # la superficie no cambia la silueta: lo ve la superficial, no esta


@pytest.mark.lento
def test_tabla_sintetica_contra_la_geometrica_y_la_superficial():
    from golillas.metodos.clasica import Clasica, perfil
    from golillas.metodos.superficial import Superficial

    aj = _piezas(150, 31)
    per = perfil("falso", aj)
    ms = dict(geom=Clasica("clasica_v3_6", per).ajustar(aj), sup=Superficial(per).ajustar(aj),
              forma=Forma().ajustar(aj))
    Sb = {k: m.puntajes_vistas(_piezas(200, 32)).max(1) for k, m in ms.items()}
    y = np.r_[np.ones(100, bool), np.zeros(200, bool)]
    A = {}
    for d in ("deformada", "muesca_exterior", "mordida_exterior", "rebaba_borde", "raya_fina", "agujero_descentrado"):
        ma = _piezas(100, 33, d)
        A[d] = {k: auc(y, np.r_[m.puntajes_vistas(ma).max(1), Sb[k]]) for k, m in ms.items()}
    assert A["deformada"]["forma"] > 0.99 and A["muesca_exterior"]["forma"] > 0.99
    assert A["mordida_exterior"]["forma"] > 0.99 and A["rebaba_borde"]["forma"] > 0.9
    assert A["raya_fina"]["forma"] < 0.6 < A["raya_fina"]["sup"]
    assert A["agujero_descentrado"]["forma"] < 0.6 < A["agujero_descentrado"]["geom"]  # silueta ciega al interior


@pytest.mark.lento
def test_menos_de_20_ms_por_vista():
    aj = _piezas(40, 31)
    m = Forma().ajustar(aj)
    t = []
    for p in _piezas(60, 32):
        a = time.perf_counter()
        m.puntajes_vistas([p])
        t.append(time.perf_counter() - a)
    assert np.median(t) < 0.020
