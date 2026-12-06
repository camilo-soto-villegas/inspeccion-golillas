"""C1 de la v7 (ADR 0023): ajuste logit, cota por razón de verosimilitud y separación (golillas/pod.py, #32)."""

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize
from scipy.special import expit, logit

from golillas import pod


def _simulado(semilla: int, b0: float = -10.0, b1: float = 1.6, n: int = 74):
    rng = np.random.default_rng(semilla)
    x = np.log(rng.uniform(100, 5000, n))
    return x, (rng.random(n) < expit(b0 + b1 * x)).astype(float)


def test_maxima_verosimilitud_igual_a_un_optimizador_generico():
    x, y = _simulado(3)
    _, l1 = pod.ajustar(np.c_[np.ones(len(y)), x], y)
    r = minimize(lambda b: -pod.loglik(b[0] + b[1] * x, y), [0, 0], method="Nelder-Mead",
                 options=dict(xatol=1e-9, fatol=1e-12, maxiter=5000))
    assert abs(-r.fun - l1) < 1e-8


def test_la_cota_queda_sobre_a90_y_el_contorno_conjunto_es_mas_ancho():
    x, y = _simulado(4)
    (b0, b1), l1 = pod.ajustar(np.c_[np.ones(len(y)), x], y)
    L90 = (logit(0.9) - b0) / b1
    uno = pod.cota_superior(x, y, 0.9, l1, L90, pod.C_UNO)
    dos = pod.cota_superior(x, y, 0.9, l1, L90, pod.C_DOS)
    assert L90 < uno < dos < np.inf
    assert abs(2 * (l1 - pod.perfil(x, y, 0.9, uno)) - pod.C_UNO) < 1e-5


def test_sin_relacion_con_el_tamano_no_hay_curva_ni_cota():
    rng = np.random.default_rng(5)
    x = np.log(rng.uniform(100, 5000, 74))
    y = (rng.random(74) < 0.6).astype(float)
    f = pod.curva_pod(x, y, np.exp(x), np.array(["stain"] * 74))
    assert f["estado"] == "sin_relacion"


def test_detecta_todas_o_separacion_completa_no_se_ajusta():
    x = np.log(np.arange(100.0, 174.0))
    g = np.array(["stain"] * 74)
    assert pod.curva_pod(x, np.ones(74), np.exp(x), g)["estado"] == "todas"
    y = (np.arange(74) >= 30).astype(float)  # las 44 más grandes detectadas, las 30 más chicas perdidas
    assert pod.curva_pod(x, y, np.exp(x), g)["estado"] == "separacion"


# ---------------------------------------------------------------- #19: log(0) y convergencia de Newton
def test_un_area_cero_o_no_finita_es_un_error_explicito():
    x, y = _simulado(3)
    g = np.array(["stain"] * len(y))
    for malo in (0.0, -5.0, np.nan, np.inf):
        area = np.exp(x).copy()
        area[0] = malo
        with pytest.raises(ValueError, match="áreas"):
            pod.curva_pod(x, y, area, g)


def test_newton_informa_si_convergio():
    x, y = _simulado(3)
    X = np.c_[np.ones(len(y)), x]
    b, l1, ok, it = pod.ajustar_informe(X, y)
    assert ok and 1 < it < 500
    _, _, ok2, it2 = pod.ajustar_informe(X, y, iters=2)
    assert not ok2 and it2 == 2
    assert np.allclose(pod.ajustar(X, y)[0], b)


def test_si_newton_no_converge_no_hay_curva(monkeypatch):
    x, y = _simulado(3)
    monkeypatch.setattr(pod, "ajustar_informe", lambda X, y, iters=500: (np.zeros(X.shape[1]), -50.0, False, 500))
    f = pod.curva_pod(x, y, np.exp(x), np.array(["stain"] * len(y)))
    assert f["estado"] == "sin_convergencia" and "a90_95" not in f


def test_curva_pod_completa_con_curva_y_mezcla_de_tipos():
    x, y = _simulado(4)
    grupo = np.where(np.arange(len(y)) % 3 == 0, "scratch", "stain")
    f = pod.curva_pod(x, y, np.exp(x), grupo)
    assert f["estado"] == "curva" and f["b1"] > 0 and f["a90"] < f["a90_95"] < f["a90_95_conjunto"]
    assert 0 <= f["frac_aseguradas"] <= 1 and "a90/95" in f["lectura"] or "no alcanza" in f["lectura"]


def test_la_banda_crece_con_p_y_queda_sobre_la_curva():
    x, y = _simulado(4)
    (b0, b1), l1 = pod.ajustar(np.c_[np.ones(len(y)), x], y)
    b = pod.banda(x, y, b0, b1, l1)
    assert len(b) == 19 and (b.a_p_95 >= b.a_p - 1e-9).all() and b.a_p.is_monotonic_increasing


def test_cota_que_no_cierra_es_infinita():
    x = np.log(np.array([100.0, 200.0, 300.0, 400.0]))
    y = np.array([0.0, 1.0, 0.0, 1.0])
    (b0, b1), l1 = pod.ajustar(np.c_[np.ones(4), x], y)
    L = (logit(0.9) - b0) / b1 if b1 > 0 else 0.0
    assert pod.cota_superior(x, y, 0.9, l1, L, pod.C_UNO) == np.inf or b1 <= 0


def test_datos_une_malas_y_areas_y_valida():
    d = pod.datos()
    assert len(d) == len(pod.METODOS) * (len(d) // len(pod.METODOS))
    assert (d[["a_max", "a_total"]] > 0).all().all() and set(d.grupo) <= {*pod.GRUPOS, "otros"}


def test_datos_con_areas_que_no_calzan(tmp_path):
    for f in ("v7_c1_areas.csv", "e13_metodos_puntajes.csv"):
        pd.read_csv(pod.RES / f).iloc[:10 if f.startswith("v7") else None].to_csv(tmp_path / f, index=False)
    with pytest.raises(ValueError, match="no calzan"):
        pod.datos(tmp_path)


def test_miles_con_punto():
    assert pod.miles(3142.4) == "3.142" and pod.miles(12) == "12"
