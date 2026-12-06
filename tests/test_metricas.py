"""Pruebas de golillas/metricas.py (#32): un AUC hecho a mano y los AUC publicados de e13."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from golillas.metricas import auc, auc_ic


def test_auc_a_mano():
    # malas 3 y 5, buenas 1, 3 y 4: pares (3>1, 3=3, 3<4, 5>1, 5>3, 5>4) → (4 + 0,5) / 6
    assert auc([1, 1, 0, 0, 0], [3, 5, 1, 3, 4]) == pytest.approx(4.5 / 6)
    assert auc([1, 0], [2, 1]) == 1.0 and auc([1, 0], [1, 2]) == 0.0


def test_reproduce_el_auc_y_su_intervalo_publicados_en_e13():
    res = Path(__file__).resolve().parents[1] / "resultados"
    T = pd.read_csv(res / "e13_metodos.csv").set_index(["conjunto", "metodo"])
    P = pd.read_csv(res / "e13_metodos_puntajes.csv")
    for clave in (("manta_red_washer", "dinomaly"), ("manta_yellow_green_washer", "clasica_4")):
        g = P[(P.conjunto == clave[0]) & (P.metodo == clave[1])]
        y, s = g.mala.to_numpy(bool), g.s.to_numpy(float)
        r = T.loc[clave]
        assert auc(y, s) == pytest.approx(r.auc, abs=1e-12)
        assert np.allclose(auc_ic(y, s), [r.auc_lo, r.auc_hi], atol=1e-12)


def test_auc_coincide_con_scikit_learn_y_el_intervalo_contiene_al_auc():
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(0)
    y = rng.random(80) < 0.4
    s = np.round(rng.normal(size=80) + 1.2 * y, 1)  # redondeado: hay empates
    assert auc(y, s) == pytest.approx(roc_auc_score(y, s), abs=1e-12)
    lo, hi = auc_ic(y, s, n=300)
    assert lo < auc(y, s) < hi and 0 <= lo and hi <= 1
    assert np.allclose(auc_ic(y, s, n=300), (lo, hi))  # semilla fija: reproducible
