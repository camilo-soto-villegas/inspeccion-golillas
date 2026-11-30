"""Pruebas del umbral conformal (ADR 0015)."""

import numpy as np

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
