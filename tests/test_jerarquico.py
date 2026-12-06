"""Modelo jerárquico beta-binomial (BDA3, 5.3) de golillas/jerarquico.py (#32)."""

import numpy as np
import pytest

from golillas import jerarquico as jq

Y = np.array([2, 3, 1, 4, 2])
N = np.array([40, 50, 30, 60, 45])  # tasa ≈ 5 %


@pytest.fixture(scope="module")
def grilla():
    return jq.Grilla(Y, N)


def test_la_posterior_es_una_distribucion_y_se_concentra(grilla):
    assert grilla.w.sum() == pytest.approx(1.0) and (grilla.w >= 0).all()
    assert grilla.masa_borde < 0.05  # con 5 sets y 230 piezas la posterior no toca los bordes


def test_la_media_de_la_poblacion_calza_con_la_tasa_observada(grilla):
    a, b = grilla.sacar(4000, np.random.default_rng(0))
    assert np.median(a / (a + b)) == pytest.approx(Y.sum() / N.sum(), abs=0.02)
    assert (a > 0).all() and (b > 0).all()


def test_p_bajo_baja_con_las_perdidas_y_y_maxima_es_el_corte(grilla):
    p = [grilla.p_bajo(y, 200) for y in range(0, 12)]
    assert all(x >= y for x, y in zip(p, p[1:])) and 0 <= p[-1] <= p[0] <= 1
    y = grilla.y_maxima(200)
    assert grilla.p_bajo(y, 200) >= jq.CONFIANZA > grilla.p_bajo(y + 1, 200)


def test_sin_piloto_la_prob_bajo_2_es_la_de_la_poblacion(grilla):
    # con un piloto de 0 malas p_bajo coincide con E[P(θ < 2 %)] de la posterior de (α, β)
    from scipy.special import betainc

    esperado = float((grilla.w * betainc(grilla.a, grilla.b, jq.META)).sum())
    assert grilla.p_bajo(0, 0) == pytest.approx(esperado, rel=1e-6)


def test_perdidas_lee_los_sets_de_e13():
    d = jq.perdidas()
    assert set(d.metodo) == set(jq.METODOS) and (d.perdidas == d.n - d.detectadas).all()
    assert d.groupby("metodo").conjunto.nunique().loc["clasica_4"] == 4  # no aplica en Edge Impulse
    assert d.groupby("metodo").conjunto.nunique().loc["dinomaly"] == 5


def test_analizar_devuelve_sets_metodo_y_assurance(monkeypatch):
    monkeypatch.setattr(jq, "N_PILOTO", np.array([50, 300]))
    monkeypatch.setattr(jq, "REPLICAS", 200)
    monkeypatch.setattr(jq, "SIMULACIONES", 200)
    d = jq.perdidas()
    sets, fila, asg = jq.analizar("dinomaly", d, np.random.default_rng(0))
    assert len(sets) == 5 and len(asg) == 2 and fila["sets"] == 5
    assert 0 <= fila["p_theta_nuevo_bajo_2"] <= 1 and fila["theta_nuevo_lo"] < fila["theta_nuevo_hi"]
    assert asg[1]["assurance"] >= asg[0]["assurance"] - 0.2
