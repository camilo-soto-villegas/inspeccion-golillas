"""#32: las 9 técnicas de bordes con golillas sintéticas de círculo nominal exacto (sin MANTA)."""

import cv2
import numpy as np
import pytest

from golillas import bordes, preproceso, segmentacion, sintetico
from golillas.metodos.clasica import D


@pytest.fixture(scope="module")
def caso():
    s = sintetico.generar(1, "ninguno")
    g = preproceso.preprocesar(s.imagen, D["preproceso"])
    return s, g, segmentacion.segmentar(g, D["segmentacion"])


def _radios(p, s):
    return np.hypot(p[:, 0] - s.cx, p[:, 1] - s.cy)


@pytest.mark.parametrize("tecnica", bordes.OPCIONES)
def test_cada_tecnica_deja_los_puntos_sobre_los_dos_circulos(tecnica, caso):
    s, g, m = caso
    pe, pi = bordes.bordes(g, m, tecnica)
    assert pe.ndim == 2 and pe.shape[1] == 2 and pi.shape[1] == 2
    assert len(pe) > 100 and len(pi) > 50
    assert abs(np.median(_radios(pe, s)) - s.r_ext) < 1.0
    assert abs(np.median(_radios(pi, s)) - s.r_int) < 1.0
    # los puntos caen dentro de la banda de ±3 px del borde de la máscara
    relleno, agujero, be, bi = bordes.bandas(m)
    for p, banda in ((pe, be), (pi, bi)):
        x = np.clip(np.round(p[:, 0]).astype(int), 0, m.shape[1] - 1)
        y = np.clip(np.round(p[:, 1]).astype(int), 0, m.shape[0] - 1)
        assert banda[y, x].mean() > 0.95


def test_el_contorno_son_los_pixeles_del_borde_de_la_mascara(caso):
    s, g, m = caso
    pe, pi = bordes.bordes(g, m, "contorno")
    relleno, agujero = segmentacion.partes(m)
    assert all(relleno[int(y), int(x)] == 1 for x, y in pe[::10])
    assert all(agujero[int(y), int(x)] == 1 for x, y in pi[::10])


def test_tecnica_desconocida_lanza_valueerror(caso):
    with pytest.raises(ValueError):
        bordes.bordes(caso[1], caso[2], "no_existe")


@pytest.mark.parametrize("tecnica", bordes.OPCIONES)
def test_una_mascara_vacia_no_deja_puntos_ni_falla(tecnica):
    g = np.random.default_rng(0).integers(0, 255, (120, 160)).astype(np.uint8)
    pe, pi = bordes.bordes(g, np.zeros_like(g), tecnica)
    assert len(pe) == 0 and len(pi) == 0


def test_bandas_son_un_anillo_de_unos_3_px_a_cada_lado_del_borde():
    m = np.zeros((100, 100), np.uint8)
    cv2.circle(m, (50, 50), 30, 1, -1)
    cv2.circle(m, (50, 50), 10, 0, -1)
    relleno, agujero, be, bi = bordes.bandas(m)
    d = np.hypot(*(np.mgrid[0:100, 0:100] - 50))
    assert be[(abs(d - 30) < 1)].all() and not be[d < 25].any() and not be[d > 35].any()
    assert bi[(abs(d - 10) < 1)].all() and not bi[d < 5].any() and not bi[d > 15].any()


def test_umbral_otsu_sin_valores_positivos_es_infinito():
    assert bordes._umbral_otsu(np.zeros(10)) == np.inf
    t = bordes._umbral_otsu(np.r_[np.full(50, 1.0), np.full(50, 9.0)])
    assert 0.9 <= t < 9.0  # cuantiza a 8 bits: la clase baja queda en el umbral o apenas bajo él


def test_nms_deja_solo_el_maximo_a_lo_ancho_de_la_rampa():
    g = np.zeros((20, 40), np.float32)
    g[:, 18:22] = [[0.0, 0.5, 1.0, 1.0]]  # un escalón suave en x
    g[:, 22:] = 1.0
    gx, gy = bordes._gradiente(g, *(lambda k: (k, k.T.copy()))(bordes.KERNELS["sobel"][0]))
    n = bordes._nms(np.hypot(gx, gy), gx, gy)
    fila = n[10]
    assert (fila > 0).sum() <= 2 and fila.argmax() in (18, 19, 20)  # un borde de 1 o 2 px, no toda la rampa


def test_umbrales_de_canny_sin_banda_usan_el_valor_por_defecto():
    g = np.zeros((20, 20), np.uint8)
    vacia = np.zeros((20, 20), bool)
    assert bordes._umbrales_banda(g, vacia, vacia) == pytest.approx((40.0, 100.0))


def test_los_umbrales_de_canny_siguen_el_contraste_del_borde():
    def umbral(contraste):
        g = np.full((60, 60), 100, np.uint8)
        g[:, 30:] = 100 + contraste
        banda = np.zeros((60, 60), bool)
        banda[:, 25:35] = True
        return bordes._umbrales_banda(g, banda, banda)[1]

    assert umbral(80) > 1.8 * umbral(40)


def test_subpixel_con_una_pieza_sin_agujero_no_falla_y_no_da_puntos_interiores():
    g = np.full((120, 160), 210, np.uint8)
    cv2.circle(g, (80, 60), 30, 90, -1, cv2.LINE_AA)
    g = cv2.GaussianBlur(g, (0, 0), 1.0)
    m = (g < 150).astype(np.uint8)
    for tecnica in ("subpixel_iso", "subpixel_grad", "canny_auto"):
        pe, pi = bordes.bordes(g, m, tecnica)
        assert len(pe) > 50 and len(pi) == 0
        assert abs(np.median(np.hypot(pe[:, 0] - 80, pe[:, 1] - 60)) - 30) < 1.0
