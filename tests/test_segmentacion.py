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


# --- #32: cobertura de las 11 técnicas de segmentación con golillas sintéticas ----------------------------------------

from golillas import sintetico  # noqa: E402


@pytest.fixture(scope="module")
def sinteticas():
    out = []
    for semilla in (1, 2, 3):
        s = sintetico.generar(semilla, "ninguno")
        out.append((s, preproceso.preprocesar(s.imagen, D["preproceso"])))
    return out


@pytest.mark.parametrize("tecnica", sorted(segmentacion.OPCIONES))
def test_cada_tecnica_segmenta_una_golilla_sintetica(tecnica, sinteticas):
    for s, g in sinteticas:
        m = segmentacion.segmentar(g, tecnica)
        assert m.shape == g.shape and m.dtype == np.uint8 and set(np.unique(m)) <= {0, 1}
        assert segmentacion.iou(m, s.mascara) > 0.85, (tecnica, segmentacion.iou(m, s.mascara))
        relleno, agujero = segmentacion.partes(m)
        assert agujero.sum() > 0 and agujero.sum() < relleno.sum()  # tiene agujero y cabe dentro del relleno
        assert (agujero & (1 - relleno)).sum() == 0


@pytest.mark.parametrize("tecnica", sorted(segmentacion.OPCIONES))
def test_un_cuadro_vacio_no_inventa_una_pieza(tecnica):
    assert segmentacion.segmentar(np.full((120, 160), 200, np.uint8), tecnica).sum() == 0


def test_tecnica_desconocida_lanza_keyerror():
    with pytest.raises(KeyError):
        segmentacion.segmentar(np.zeros((8, 8), np.uint8), "no_existe")


def test_partes_de_una_mascara_vacia_y_de_un_disco_sin_agujero():
    vacia = np.zeros((50, 50), np.uint8)
    r, a = segmentacion.partes(vacia)
    assert r.sum() == 0 and a.sum() == 0
    disco = np.zeros((50, 50), np.uint8)
    cv2.circle(disco, (25, 25), 15, 1, -1)
    r, a = segmentacion.partes(disco)
    assert r.sum() == disco.sum() and a.sum() == 0


def test_partes_elige_el_agujero_mas_grande():
    m, (cx, cy) = _anillo(R=100, r=30)
    cv2.circle(m, (cx + 65, cy), 4, 0, -1)  # una perforación mayor que el ruido, menor que el agujero central
    relleno, agujero = segmentacion.partes(m)
    assert agujero[cy, cx] == 1 and agujero[cy, cx + 65] == 0
    assert relleno[cy, cx + 65] == 1


def test_iou_de_vacias_iguales_y_disjuntas():
    a, b = np.zeros((10, 10), np.uint8), np.zeros((10, 10), np.uint8)
    assert segmentacion.iou(a, b) == 1.0  # dos máscaras vacías coinciden
    a[:5], b[5:] = 1, 1
    assert segmentacion.iou(a, b) == 0.0
    assert segmentacion.iou(a, a) == 1.0
    b[:] = 0
    b[:2] = 1
    assert segmentacion.iou(a, b) == pytest.approx(2 / 5)


def test_limpiar_de_una_imagen_sin_nada_devuelve_vacia_y_sin_huecos():
    m, huecos = segmentacion.limpiar_detallada(np.zeros((30, 30), np.uint8))
    assert m.sum() == 0 and len(huecos) == 0


def test_limpiar_detallada_ignora_el_fondo_exterior_al_contar_huecos():
    m, _ = _anillo(R=60, alto=200, ancho=200)
    _, huecos = segmentacion.limpiar_detallada(m)
    assert len(huecos) == 1 and huecos[0] == pytest.approx(np.pi * 40**2, rel=0.03)  # solo el agujero, no el fondo
