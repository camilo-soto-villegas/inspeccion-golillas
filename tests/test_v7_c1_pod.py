"""C1 de la v7 (ADR 0023): ajuste logit, cota por razón de verosimilitud y separación (scripts/v7_c1_pod.py)."""

import importlib.util
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

_spec = importlib.util.spec_from_file_location(
    "v7_c1_pod", Path(__file__).resolve().parents[1] / "scripts" / "v7_c1_pod.py"
)
pod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pod)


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
