"""Pruebas de la clásica superficial (#9) con el sintético: sin MANTA ni pruebas selladas."""

import time

import cv2
import numpy as np
import pytest

from golillas import sintetico
from golillas.conjuntos import Pieza
from golillas.metodos import FAMILIA, crear
from golillas.metodos.clasica import Clasica, perfil
from golillas.metodos.superficial import NA, NR, Superficial, banda_polar, circulos, respuestas
from golillas.metricas import auc


def _piezas(n, semilla, defecto="ninguno"):
    blanca = np.full((64, 64, 3), 255, np.uint8)  # la vista 0 no mide nada; la de arriba es la 1
    return [Pieza(f"{defecto}{i}", [blanca, sintetico.generar(semilla * 1000 + i, defecto).imagen],
                  defecto != "ninguno", defecto, "ajusta") for i in range(n)]


@pytest.fixture(scope="module")
def ajustado():
    aj = _piezas(40, 1)
    per = perfil("falso", aj)
    return per, Superficial(per).ajustar(aj), Clasica("clasica_v3_6", per).ajustar(aj)


def test_esta_en_la_lista_de_metodos_y_se_crea_con_la_interfaz_comun(ajustado):
    per = ajustado[0]
    assert FAMILIA["superficial"] == "clasica"
    assert isinstance(crear("superficial", per), Superficial)
    assert crear("superficial", per, todas_las_vistas=True).todas


def test_la_banda_polar_pone_cada_cosa_en_su_angulo_y_radio():
    img = np.full((200, 200), 100, np.uint8)
    cv2.circle(img, (100, 100), 60, 150, -1)
    cv2.circle(img, (100, 100), 20, 100, -1)
    cv2.circle(img, (100 + 40, 100), 3, 255, -1)  # punto a 0° y a ρ = 0,5
    b = banda_polar(img, (100, 100, 60), (100, 100, 20))
    assert b.shape == (NR, NA)
    fila, col = np.unravel_index(np.argmax(b), b.shape)
    assert col in (0, 1, NA - 1) and abs(fila - (0.5 - 0.15) / 0.7 * (NR - 1)) <= 1.5
    assert abs(float(np.median(b)) - 150) < 5


def test_las_respuestas_distinguen_una_raya_de_un_fondo_parejo():
    rng = np.random.default_rng(0)
    plano = 120 + rng.normal(0, 2, (NR, NA)).astype(np.float32)
    raya = plano.copy()
    cv2.line(raya, (100, 6), (130, 16), 170.0, 1)
    R0, R1 = respuestas(plano), respuestas(raya)
    assert R0.shape == (9, NR, NA)
    assert (R1.max((1, 2)) > 2 * R0.max((1, 2))).sum() >= 5  # varias respuestas la ven


def test_circulos_recupera_el_anillo_y_none_si_no_hay_golilla():
    s = sintetico.generar(3, "ninguno")
    ext, inte = circulos(cv2.cvtColor(s.imagen, cv2.COLOR_BGR2GRAY))
    assert np.hypot(ext[0] - s.cx, ext[1] - s.cy) < 1.5 and abs(ext[2] - s.r_ext) < 2
    assert abs(inte[2] - s.r_int) < 2
    assert circulos(np.full((200, 200), 200, np.uint8)) is None


def test_lo_que_no_se_mide_da_infinito_y_las_buenas_dan_finito(ajustado):
    _, sup, _ = ajustado
    blanca = Pieza("x", [np.full((480, 640, 3), 255, np.uint8)] * 2, True, "x", "prueba")
    S = sup.puntajes_vistas([blanca] + _piezas(5, 2))
    assert S.shape == (6, 1) and np.isposinf(S[0, 0]) and np.isfinite(S[1:, 0]).sum() >= 4


def test_todas_las_vistas_da_una_columna_por_vista():
    aj = _piezas(20, 1)
    per = perfil("falso", aj)
    m = Superficial(per, todas_las_vistas=True)
    assert [v[0] for v in m.vistas] == [0, 1]
    m.vistas = m.vistas[1:]  # la vista 0 es blanca: no se puede ajustar; la 1 sí
    m.ajustar(aj)
    assert m.puntajes_vistas(_piezas(3, 2)).shape == (3, 1)


def test_ve_rayas_manchas_perforaciones_y_brillo_que_la_geometrica_no_ve(ajustado):
    _, sup, geo = ajustado
    buenas = _piezas(25, 2)
    sb, gb = sup.puntajes_vistas(buenas)[:, 0], geo.puntajes_vistas(buenas)[:, 0]
    for d in ("raya_fina", "mancha", "perforacion", "brillo_especular"):
        malas = _piezas(15, 3, d)
        y = np.r_[np.zeros(25), np.ones(15)]
        a_sup = auc(y, np.r_[sb, sup.puntajes_vistas(malas)[:, 0]])
        a_geo = auc(y, np.r_[gb, geo.puntajes_vistas(malas)[:, 0]])
        assert a_sup > 0.9, d
        margen = 0.15 if d in ("raya_fina", "mancha") else 0  # el poro y el brillo también cortan la máscara
        assert a_sup > a_geo + margen, d


@pytest.mark.lento
def test_menos_de_100_ms_por_vista(ajustado):
    _, sup, _ = ajustado
    p = _piezas(10, 4)
    sup.puntajes_vistas(p[:2])
    t = time.perf_counter()
    sup.puntajes_vistas(p)
    assert (time.perf_counter() - t) / len(p) < 0.1
