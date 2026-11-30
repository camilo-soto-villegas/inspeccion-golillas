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
