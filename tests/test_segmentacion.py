"""#26: `limpiar` no tapa perforaciones ni el agujero de golillas de agujero chico, y vacía lo que toca el borde."""

import cv2
import numpy as np
import pytest

from golillas import preproceso, rasgos, segmentacion
from golillas.metodos.clasica import D, cadena


def _anillo(R=110, r=40, alto=480, ancho=640, centro=None):
    cx, cy = centro or (ancho // 2, alto // 2)
    m = np.zeros((alto, ancho), np.uint8)
    cv2.circle(m, (cx, cy), R, 1, -1)
    cv2.circle(m, (cx, cy), r, 0, -1)
    return m, (cx, cy)


def _perforar(m, xy, area):
    r = int(round(np.sqrt(area / np.pi)))
    out = m.copy()
    cv2.circle(out, xy, r, 0, -1)
    return out, int((m.astype(int) - out).sum())


def _n_agujeros(m):
    """Lo mismo que `n_agujeros` de rasgos.calcular: huecos de más de 20 px² dentro del relleno."""
    relleno, _ = segmentacion.partes(m)
    st = cv2.connectedComponentsWithStats((relleno & (1 - m)).astype(np.uint8), connectivity=4)[2]
    return int((st[1:, 4] > 20).sum())


def test_una_perforacion_de_100_px2_sobrevive_y_sube_n_agujeros():
    m, (cx, cy) = _anillo()
    p, perdido = _perforar(m, (cx + 75, cy), 100)
    assert 80 < perdido < 130
    sin, con = segmentacion.limpiar(m), segmentacion.limpiar(p)
    assert np.array_equal(con, p)  # no se tapó
    assert rasgos.huecos_anillo(con) == (1, pytest.approx(perdido, abs=1))
    assert _n_agujeros(con) == _n_agujeros(sin) + 1


def test_el_ruido_de_pocos_pixeles_si_se_tapa():
    m, (cx, cy) = _anillo()
    m[cy, cx + 70] = 0
    m[cy + 5 : cy + 7, cx - 70 : cx - 68] = 0
    assert np.array_equal(segmentacion.limpiar(m), _anillo()[0])
    assert segmentacion.limpiar_detallada(m)[1].tolist().count(1) == 1  # los huecos chicos se miden antes de tapar


@pytest.mark.parametrize("r", [60, 25, 22, 18, 12])
def test_el_agujero_central_se_conserva_aunque_sea_chico(r):
    m, _ = _anillo(R=110, r=r)
    assert np.array_equal(segmentacion.limpiar(m), m)
    assert segmentacion.partes(segmentacion.limpiar(m))[1].sum() > 0


def test_un_agujero_central_diminuto_no_se_tapa_aunque_este_bajo_el_corte():
    m, _ = _anillo(R=110, r=2)  # ≈ 13 px² < AREA_RUIDO
    assert segmentacion.limpiar(m)[240, 320] == 0


def test_una_pieza_que_toca_el_borde_queda_vacia():
    m, _ = _anillo(R=60, centro=(40, 240))  # corta el borde izquierdo
    assert segmentacion.limpiar(m).sum() == 0


def test_una_pieza_entera_gana_a_un_fondo_que_toca_el_borde_menor_que_ella():
    m, _ = _anillo(R=60)
    m[:, :5] = 1  # franja pegada al borde, más chica que 20 veces la pieza
    out = segmentacion.limpiar(m)
    assert out.sum() > 0 and out[:, :5].sum() == 0


def _foto_anillo(r_int, R=50):
    img = np.full((240, 320, 3), 215, np.uint8)
    cv2.circle(img, (160, 120), R, (90, 90, 90), -1, cv2.LINE_AA)
    cv2.circle(img, (160, 120), r_int, (215, 215, 215), -1, cv2.LINE_AA)
    return cv2.GaussianBlur(img, (0, 0), 0.7)


def test_una_golilla_con_d_sobre_D_de_0_2_conserva_el_agujero_y_se_mide():
    r = cadena(_foto_anillo(r_int=10))  # d/D = 20/100
    assert np.isfinite(r["razon_radios"]) and 0.15 < r["razon_radios"] < 0.25
    assert np.isfinite(r["excentricidad"]) and np.isfinite(r["circularidad"])
    g = preproceso.preprocesar(_foto_anillo(10), D["preproceso"])
    m = segmentacion.segmentar(g, D["segmentacion"])
    assert segmentacion.partes(m)[1].sum() > 0  # el agujero está en la máscara
