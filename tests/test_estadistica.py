"""Pruebas de golillas/estadistica.py con valores conocidos (#5, #6 y #32)."""

import numpy as np
import pytest

from golillas.decision import ic_exacto
from golillas.estadistica import Plan, cota_superior, intervalo_bilateral, n_minimo, p_aceptar, plan


def test_con_0_de_149_la_cota_unilateral_baja_del_2_y_la_bilateral_no():
    """Criterio de #5: el 149 sale de la cota unilateral; con la bilateral harían falta 183."""
    assert cota_superior(0, 149) < 0.02
    assert intervalo_bilateral(0, 149)[1] > 0.02
    assert intervalo_bilateral(0, 183)[1] < 0.02 < intervalo_bilateral(0, 182)[1]


def test_dinomaly_roja_4_de_74_unilateral_11_9_y_bilateral_13_3():
    assert cota_superior(4, 74) == pytest.approx(0.1194, abs=5e-4)
    assert intervalo_bilateral(4, 74)[1] == pytest.approx(0.1327, abs=5e-4)


def test_el_intervalo_bilateral_es_el_de_ic_exacto():
    for k, n in ((0, 10), (1, 74), (4, 74), (17, 17), (30, 100)):
        assert np.allclose(intervalo_bilateral(k, n), ic_exacto(k, n))


def test_la_cota_es_la_tasa_con_la_que_perder_k_o_menos_tiene_probabilidad_5():
    for k, n in ((0, 149), (3, 386), (12, 386), (22, 1567)):
        assert p_aceptar(n, k, cota_superior(k, n)) == pytest.approx(0.05, abs=1e-9)


def test_n_minimo_da_149_con_cero_fallas_y_ninguno_menor_sirve():
    assert [n_minimo(0.02, c) for c in range(4)] == [149, 236, 313, 386]
    for c in range(4):
        n = n_minimo(0.02, c)
        assert cota_superior(c, n) <= 0.02 < cota_superior(c, n - 1)


def test_el_plan_de_la_v7_es_386_con_12_y_demuestra_5_no_2():
    p = plan(0.02, 0.05)
    assert p == Plan(386, 12)
    assert p.riesgo_cliente(0.05) <= 0.05 and p.riesgo_fabricante(0.02) <= 0.05
    assert 0.02 < cota_superior(12, 386) <= 0.05


def test_planes_para_2_por_ciento_y_son_los_mas_chicos():
    for p_bueno, esperado in ((0.005, Plan(523, 5)), (0.01, Plan(1567, 22))):
        p = plan(p_bueno, 0.02)
        assert p == esperado
        assert p.riesgo_cliente(0.02) <= 0.05 and p.riesgo_fabricante(p_bueno) <= 0.05
        # con una mala menos no hay c que cumpla los dos riesgos
        n = p.n - 1
        assert not any(p_aceptar(n, c, 0.02) <= 0.05 and p_aceptar(n, c, p_bueno) >= 0.95 for c in range(n + 1))


def test_curva_oc_de_cero_fallas_en_149_como_en_el_issue_6():
    assert p_aceptar(149, 0, 0.01) == pytest.approx(0.224, abs=1e-3)
    assert p_aceptar(149, 0, 0.005) == pytest.approx(0.474, abs=1e-3)
    assert p_aceptar(149, 0, 0.02) == pytest.approx(0.049, abs=1e-3)


def test_casos_borde():
    assert cota_superior(5, 5) == 1.0 and np.isnan(cota_superior(0, 0))
    with pytest.raises(ValueError):
        plan(0.03, 0.02)


# ---------------------------------------------------------------- SPRT exacto (#3)
def _simular(s, p, pilotos=20_000, semilla=0):
    rng = np.random.default_rng(semilla)
    zp, zd = np.log(s.p1 / s.p0), np.log((1 - s.p1) / (1 - s.p0))
    llr, perdidas = np.zeros(pilotos), np.zeros(pilotos, int)
    abiertos, acepta, n_dec = np.ones(pilotos, bool), np.zeros(pilotos, bool), np.full(pilotos, s.n_max)
    for n in range(1, s.n_max + 1):
        x = rng.random(pilotos) < p
        llr += np.where(x, zp, zd)
        perdidas += x
        r, a = abiertos & (llr >= s.a), abiertos & (llr <= s.b)
        acepta |= a
        n_dec[r | a] = n
        abiertos &= ~(r | a)
    acepta[abiertos] = perdidas[abiertos] <= s.c_max
    return acepta.mean(), n_dec.mean(), n_dec.std()


def test_sprt_exacto_contra_la_simulacion():
    from golillas.estadistica import SPRT

    s = SPRT.wald(0.02, 0.05)
    for p in (0.0, 0.02, 0.035, 0.05):
        acepta, n_med, n_sd = _simular(s, p)
        e_acepta, e_n, _ = s.exacto(p)
        assert abs(e_acepta - acepta) <= 4 * np.sqrt(max(acepta * (1 - acepta), 1e-6) / 20_000) + 1e-9, p
        assert abs(e_n - n_med) <= 4 * n_sd / np.sqrt(20_000) + 1e-9, p


def test_el_sprt_de_la_v7_no_cumple_sus_riesgos_y_calibrado_si():
    from golillas.estadistica import SPRT, calibrar_sprt

    s = SPRT.wald(0.02, 0.05)
    assert (s.n_max, s.c_max) == (386, 12)
    al, be = s.riesgos()
    assert al == pytest.approx(0.0581, abs=5e-4) and be == pytest.approx(0.0677, abs=5e-4)
    c = calibrar_sprt(0.02, 0.05)
    al, be = c.riesgos()
    assert al <= 0.05 and be <= 0.05
    assert c.a >= s.a and c.b <= s.b
    assert c.exacto(0.02)[1] < 386 and c.exacto(0.05)[1] < 386  # igual revisa menos que la prueba fija


def test_con_limites_muy_abiertos_el_sprt_es_la_prueba_fija():
    from golillas.estadistica import SPRT

    s = SPRT(0.02, 0.05, 1e9, -1e9, 386, 12)
    for p in (0.01, 0.02, 0.05):
        assert s.exacto(p)[0] == pytest.approx(p_aceptar(386, 12, p), abs=1e-12)
        assert s.exacto(p)[1] == pytest.approx(386)
