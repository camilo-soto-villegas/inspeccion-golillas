"""Pruebas del umbral conformal (ADR 0015)."""

import numpy as np
import pytest
from scipy.stats import chi2, f

from golillas.decision import umbral_conformal


def test_con_33_buenas_y_alfa_3_por_ciento_el_umbral_es_la_mayor():
    s = np.arange(1, 34, dtype=float)  # 33 puntajes
    assert umbral_conformal(s, 0.03) == 33.0


def test_con_32_buenas_y_alfa_3_por_ciento_no_hay_umbral():
    assert umbral_conformal(np.arange(32, dtype=float), 0.03) == float("inf")


def test_el_rango_es_ceil_de_n_mas_1_por_1_menos_alfa():
    s = np.random.default_rng(1).permutation(np.arange(1, 151, dtype=float))  # 150 buenas
    assert umbral_conformal(s, 0.03) == 147.0  # ⌈151 · 0,97⌉ = 147
    assert umbral_conformal(s, 0.015) == 149.0  # ⌈151 · 0,985⌉ = 149


def test_los_puntajes_no_finitos_no_calibran():
    s = np.r_[np.arange(1, 34, dtype=float), np.nan, np.inf]
    assert umbral_conformal(s, 0.03) == 33.0


def test_la_tasa_de_falsas_alarmas_no_pasa_de_alfa_en_promedio():
    rng = np.random.default_rng(0)
    falsas = []
    for _ in range(4000):
        cal, nueva = rng.normal(size=50), rng.normal()
        falsas.append(nueva > umbral_conformal(cal, 0.1))
    assert np.mean(falsas) <= 0.1 + 0.015  # garantía ≤ α, con margen para el ruido de 4.000 sorteos


def test_clase_aiag_con_los_conteos_de_manta():
    from golillas.decision import clase_aiag

    assert clase_aiag(1, 74, 7, 148) == "aceptable"  # 1,4 % y 4,7 %
    assert clase_aiag(2, 74, 7, 148) == "marginal"  # 2,7 % de no detección
    assert clase_aiag(1, 72, 8, 144) == "marginal"  # 5,6 % de falsas
    assert clase_aiag(4, 72, 15, 144) == "inaceptable"  # 10,4 % de falsas


def test_ic_exacto_contiene_la_tasa_y_da_la_cota_del_adr():
    from golillas.decision import ic_exacto

    lo, hi = ic_exacto(1, 74)
    assert lo < 1 / 74 < hi
    assert abs(hi - 0.0730) < 0.001  # IC95 bilateral; la cota unilateral del ADR (6,3 %) es menor
    assert all(np.isnan(ic_exacto(0, 0)))


# ---------------------------------------------------------------- estados de decisión (#2)
INF, NAN = float("inf"), float("nan")


def test_sin_medir_con_umbral_infinito_no_se_aprueba():
    """El caso de #2: ∞ > ∞ es False, y con `s > u` la pieza sin medir pasaba."""
    from golillas.decision import Estado, estado

    assert estado(INF, INF) is Estado.SIN_UMBRAL
    assert estado(INF, INF).retira


def test_nan_en_una_vista_queda_no_evaluable():
    """np.max propaga NaN y NaN > u es False: con `S.max(1) > u` la pieza se aprobaba."""
    from golillas.decision import Estado, estado

    assert estado([0.1, NAN, 0.2, 0.1, 0.1], 0.5) is Estado.NO_EVALUABLE


def test_umbral_nan_o_infinito_queda_sin_umbral():
    from golillas.decision import Estado, estado

    for u in (NAN, INF, -INF):
        assert estado(0.1, u) is Estado.SIN_UMBRAL


def test_ninguna_combinacion_invalida_termina_aprobada():
    from golillas.decision import Estado, estado

    for s in (INF, -INF, NAN, [0.1, NAN], [], 0.1):
        for u in (INF, -INF, NAN, 0.5):
            if s == 0.1 and u == 0.5:
                continue  # la única combinación válida
            assert estado(s, u) is not Estado.APROBADA, (s, u)


def test_clasificacion_normal_y_se_retira_solo_si_supera():
    from golillas.decision import Estado, estados, retiradas

    est = estados([[1.0, 2.0], [3.0, 9.0], [5.0, 5.0], [INF, 1.0]], 5.0)
    assert list(est) == [Estado.APROBADA, Estado.RETIRAR, Estado.APROBADA, Estado.NO_EVALUABLE]
    assert retiradas(est).tolist() == [False, True, False, True]
    assert all(isinstance(e, Estado) for e in est)  # no texto plano: `e.retira` tiene que existir


def test_sin_buenas_suficientes_para_el_umbral_no_se_aprueba_ninguna():
    from golillas.decision import Estado, estados

    u = umbral_conformal(np.arange(32, dtype=float), 0.03)  # ∞: hacen falta 33 buenas
    assert all(e is Estado.SIN_UMBRAL for e in estados(np.arange(5, dtype=float), u))


def test_las_tablas_de_e13_no_aprueban_piezas_sin_medir_ni_sin_umbral():
    """Criterio de #2 sobre los resultados guardados (scripts/e13_estados.py)."""
    from pathlib import Path

    import pandas as pd

    res = Path(__file__).resolve().parents[1] / "resultados"
    for nombre in ("metodos", "informa"):
        P = pd.read_csv(res / f"e13_{nombre}_puntajes.csv")
        assert P[~np.isfinite(P.s) | ~np.isfinite(P.umbral)].retira.all(), nombre
    T = pd.read_csv(res / "e13_informa.csv")
    renuka = T[T.conjunto == "roboflow_renuka_washer_defect"]
    assert len(renuka) == 8 and (renuka.clase_aiag == "sin umbral").all() and renuka.malas.isna().all()


# ---------------------------------------------------------------- #28: umbral de Mahalanobis con n = 15 y d = 4
CORR = np.array([[1, .5, .3, 0], [.5, 1, .2, .2], [.3, .2, 1, -.3], [0, .2, -.3, 1.]])


def _falsa_alarma(umbral, repeticiones, semilla, corr, nuevas=300, n=15, **kw):
    """Falsa alarma real (fracción de buenas nuevas gaussianas que supera el umbral) promediada en las calibraciones."""
    from golillas.decision import Mahalanobis

    rng = np.random.default_rng(semilla)
    L = np.linalg.cholesky(corr)
    tasas = []
    for _ in range(repeticiones):
        m = Mahalanobis(umbral=umbral, **kw).fit(rng.normal(size=(n, 4)) @ L.T)
        tasas.append(float((m.puntaje(rng.normal(size=(nuevas, 4)) @ L.T) > m.t).mean()))
    return float(np.mean(tasas))


def test_hotelling_con_ledoit_wolf_es_mucho_mas_conservador_de_lo_declarado():
    """El bug de #28: el nominal es 0,1 %, la falsa alarma real es unas decenas de veces menor."""
    assert _falsa_alarma("hotelling", 150, 0, np.eye(4)) < 0.001 / 5


def test_conformal_dejar_una_fuera_con_15_buenas_da_alfa_1_sobre_16():
    from golillas.decision import Mahalanobis, _ajuste_n, umbral_conformal

    X = np.random.default_rng(0).normal(size=(15, 4))
    m = Mahalanobis(umbral="conformal").fit(X)
    assert m.alfa == pytest.approx(1 / 16) and m.p == pytest.approx(15 / 16)
    assert umbral_conformal(m.loo, 1 / 16) == m.loo.max()  # el mayor de los 15 puntajes sin ella
    assert m.t == pytest.approx(m.loo.max() * _ajuste_n(15, 4)) and 0.97 < _ajuste_n(15, 4) < 0.98
    assert _ajuste_n(5, 4) == 1.0
    assert len(m.loo) == 15 and m.parametros()["umbral"] == m.t and m.parametros()["p"] == pytest.approx(15 / 16)
    # p = 0,999 no se alcanza: con 15 buenas α < 1/16 no tiene umbral conformal
    assert Mahalanobis(umbral="conformal", alfa=0.001).fit(X).t == float("inf")
    # puntuar con el modelo que la incluye queda más bajo: por eso se deja una fuera
    assert m.puntaje(X).max() < m.t


def test_conformal_con_15_buenas_falsa_alarma_cerca_de_1_sobre_16_rapido():
    """Versión corta (ruido de ±0,3 puntos): la de ±30 % con 2.000 calibraciones es la marcada `lento`."""
    for corr in (np.eye(4), CORR):
        fa = _falsa_alarma("conformal", 300, 1, corr)
        assert 0.03 <= fa <= 1.3 / 16, fa


@pytest.mark.lento
def test_conformal_con_15_buenas_falsa_alarma_dentro_de_30_por_ciento_de_1_sobre_16():
    """Criterio de #28: |falsa alarma − nominal| ≤ 30 % del nominal (6,25 % con 15 buenas), n = 15 y d = 4."""
    for corr in (np.eye(4), CORR):
        fa = _falsa_alarma("conformal", 2000, 11, corr)
        assert 0.7 / 16 <= fa <= 1.3 / 16, fa


def test_modelos_y_tolerancias_basicos():
    from golillas.decision import Tolerancias, modelos

    rng = np.random.default_rng(0)
    Xb = rng.normal(size=(60, 4))
    Xm = rng.normal(size=(10, 4)) + 8
    X, y = np.r_[Xb, Xm], np.r_[np.zeros(60, int), np.ones(10, int)]
    t = Tolerancias(4).fit(Xb)
    assert t.predecir(Xm).all() and not t.predecir(Xb).mean() > 0.2
    assert t.culpable(Xm[0], list("abcd")) and set(t.parametros()) == {"k", "mediana", "escala"}
    for nombre, mod in modelos().items():
        mod.fit(Xb, X, y)
        pred = mod.predecir(X)
        assert pred.shape == (70,), nombre
        assert mod.puntaje(X).shape == (70,), nombre
        assert pred[60:].mean() > pred[:60].mean(), nombre  # retira más las malas que las buenas


def test_mahalanobis_chi2_hotelling_y_parametros_guardados():
    from golillas.decision import Mahalanobis, mahalanobis_desde

    X = np.random.default_rng(3).normal(size=(30, 4))
    chi, hot = Mahalanobis().fit(X), Mahalanobis(umbral="hotelling").fit(X)
    assert chi.t < hot.t
    assert hot.t == pytest.approx(4 * 31 * 29 / (30 * 26) * f.ppf(0.999, 4, 26))
    assert np.allclose(mahalanobis_desde(hot.parametros(), X), hot.puntaje(X))
    assert Mahalanobis(umbral="hotelling").fit(X[:4]).t == pytest.approx(chi2.ppf(0.999, 4))  # n ≤ d: sin Hotelling


def test_calibrar_conformal_reproduce_la_calibracion_guardada_y_el_inspector_la_usa():
    import json

    import pandas as pd

    from golillas.datos import RAIZ
    from golillas.decision import Estado, calibrar_conformal
    from golillas.inspector import CALIBRACION, Inspector

    cal = json.loads(CALIBRACION.read_text(encoding="utf-8"))
    assert cal["modelo"] == "mahalanobis_conformal" and cal["parametros"]["p"] == pytest.approx(15 / 16)
    nuevo = calibrar_conformal(cal, pd.read_csv(RAIZ / "resultados" / "e05_rasgos.csv"))
    assert nuevo["parametros"]["umbral"] == pytest.approx(cal["parametros"]["umbral"])
    assert 10 < cal["parametros"]["umbral"] < 56.18  # bajó respecto de Hotelling (56,2)
    assert Inspector(nuevo).modelo == "mahalanobis_conformal"
    assert Inspector(nuevo)._puntaje(np.array(cal["parametros"]["media"])[None, :])[1] == cal["parametros"]["umbral"]
    assert Estado.RETIRAR.retira
