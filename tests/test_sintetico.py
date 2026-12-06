import cv2
import numpy as np

from golillas import sintetico


def test_area_de_la_mascara_coincide_con_el_circulo():
    for semilla in range(5):
        s = sintetico.generar(semilla, defecto="ninguno")
        area = np.pi * (s.r_ext**2 - s.r_int**2)
        assert abs(s.mascara.sum() - area) / area < 0.01


def test_es_reproducible_y_los_defectos_quitan_o_cambian_material():
    a, b = sintetico.generar(7, defecto="muesca_exterior"), sintetico.generar(7, defecto="muesca_exterior")
    assert np.array_equal(a.imagen, b.imagen)
    assert a.clase == "mala"
    area = np.pi * (a.r_ext**2 - a.r_int**2)
    assert a.mascara.sum() < area


def _diferencia(semilla, defecto, **kw):
    """(golilla sin defecto, con defecto, |diferencia| de gris entre las dos imágenes)."""
    a, b = sintetico.generar(semilla, "ninguno"), sintetico.generar(semilla, defecto, **kw)
    return a, b, np.abs(a.imagen.astype(int) - b.imagen.astype(int)).mean(2)


def test_defectos_incluye_los_de_superficie_y_el_sorteo_por_defecto_no_cambia():
    assert {"raya_fina", "mancha", "perforacion", "rebaba_borde", "brillo_especular"} <= set(sintetico.DEFECTOS)
    assert len(sintetico.DEFECTOS_FORMA) == 6
    # el sorteo de siempre no toca los de superficie: el banco de e00 a e08 es el mismo
    assert {s.defecto for s in sintetico.lote(80, semilla=3)} <= {"ninguno", *sintetico.DEFECTOS_FORMA}
    assert sintetico.generar(11).defecto_mascara is None


def test_la_golilla_es_la_misma_con_y_sin_defecto_de_superficie():
    for d in ("raya_fina", "mancha", "brillo_especular"):
        a, b, dif = _diferencia(4, d)
        assert np.array_equal(a.mascara, b.mascara)
        cerca = cv2.dilate(b.defecto_mascara, np.ones((15, 15), np.uint8)) > 0  # halo del defecto (desenfoque, JPEG)
        assert dif[~cerca].mean() < 0.05  # lejos del defecto solo queda ruido de JPEG (bloques de 8 × 8)


def test_la_mascara_de_verdad_cubre_el_cambio_de_cada_defecto_de_superficie():
    for d in ("raya_fina", "mancha", "brillo_especular"):
        for semilla in range(6):
            a, b, dif = _diferencia(semilla, d)
            m = b.defecto_mascara > 0
            assert b.clase == "mala" and b.defecto == d
            assert 20 < m.sum() < 700
            assert (b.mascara[m] > 0).all()  # cae sobre el material
            assert dif[m].mean() > 10 > dif[~m].mean() * 10  # el cambio está dentro de la máscara
            assert dif[~m].mean() < 0.1


def test_la_perforacion_es_un_hueco_del_material_dentro_del_anillo():
    for semilla in range(6):
        a, b, _ = _diferencia(semilla, "perforacion")
        m = b.defecto_mascara > 0
        assert 25 < m.sum() < 170  # 30–150 px² de área
        assert (b.mascara[m] == 0).mean() > 0.9
        quitado = int(a.mascara.sum()) - int(b.mascara.sum())
        assert abs(quitado - m.sum()) <= 0.1 * m.sum() + 3
        y, x = np.nonzero(m)
        r = np.hypot(x.mean() - b.cx, y.mean() - b.cy)
        assert b.r_int + 3 < r < b.r_ext - 3


def test_la_rebaba_agrega_material_fuera_del_circulo_exterior():
    for semilla in range(6):
        a, b, _ = _diferencia(semilla, "rebaba_borde")
        m = b.defecto_mascara > 0
        assert 6 < m.sum() < 60
        assert b.mascara.sum() > a.mascara.sum()
        y, x = np.nonzero(m)
        assert (np.hypot(x - b.cx, y - b.cy) > b.r_ext - 0.5).all()
        assert (b.mascara[m] > 0).mean() > 0.6


def test_la_severidad_escala_el_contraste():
    _, fuerte, d1 = _diferencia(5, "raya_fina", severidad=1.0)
    _, suave, d2 = _diferencia(5, "raya_fina", severidad=0.4)
    m = fuerte.defecto_mascara > 0
    assert d2[m].mean() < 0.6 * d1[m].mean()
