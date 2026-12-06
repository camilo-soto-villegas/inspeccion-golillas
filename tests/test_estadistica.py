"""Pruebas de golillas/estadistica.py con valores conocidos (#5, #6 y #32)."""

import math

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


# ---------------------------------------------------------------- falso rechazo con no medidas (#7)
def _fr(p_nm, alfa_umbral_de, reps=3000, n_cal=300, semilla=0):
    """(falso rechazo total esperado de una buena nueva, fracción de calibraciones sin umbral).

    Puntajes normales; el promedio es sobre las calibraciones con umbral (sin umbral no se aprueba nada).
    """
    from scipy.stats import norm

    from golillas.decision import umbral_conformal

    rng = np.random.default_rng(semilla)
    fr, sin = [], 0
    for _ in range(reps):
        no_med = rng.random(n_cal) < p_nm
        u = umbral_conformal(np.where(no_med, np.inf, rng.normal(size=n_cal)), alfa_umbral_de(int(no_med.sum()), n_cal))
        if np.isfinite(u):
            fr.append(p_nm + (1 - p_nm) * norm.sf(u))
        else:
            sin += 1
    return float(np.mean(fr)) if fr else float("nan"), sin / reps


def test_sin_corregir_las_no_medidas_el_falso_rechazo_pasa_del_5():
    """El ejemplo de #7: con 4 % sin medir y el umbral al 3 %, el total pasa del 5 % (sale 6,65 %)."""
    assert _fr(0.04, lambda ne, n: 0.03)[0] > 0.06


def test_con_alfa_corregido_el_falso_rechazo_total_queda_bajo_el_5():
    from golillas.estadistica import alfa_con_no_medidas

    for p_nm in (0.0, 0.01, 0.03):
        fr, _ = _fr(p_nm, lambda ne, n: alfa_con_no_medidas(0.05, ne, n))
        assert fr <= 0.05, p_nm


def test_si_no_hay_umbral_que_cumpla_queda_sin_umbral():
    """Con 3 % sin medir y 300 buenas, la cota de las no medidas suele pasar del 5 %: no se promete nada."""
    from golillas.estadistica import alfa_con_no_medidas

    assert _fr(0.03, lambda ne, n: alfa_con_no_medidas(0.05, ne, n))[1] > 0.5
    assert alfa_con_no_medidas(0.05, 30, 300) == 0.0  # 10 % sin medir
    q = cota_superior(0, 10_000)
    assert alfa_con_no_medidas(0.05, 0, 10_000) == pytest.approx((0.05 - q) / (1 - q))


def test_falso_rechazo_separa_medicion_y_decision():
    from golillas.decision import Estado
    from golillas.estadistica import falso_rechazo

    est = [Estado.APROBADA] * 90 + [Estado.RETIRAR] * 6 + [Estado.NO_EVALUABLE] * 4
    r = falso_rechazo(est)
    assert (r["no_evaluables"], r["retiradas_por_decision"], r["retiradas"]) == (4, 6, 10)
    assert r["tasa_total"] == pytest.approx(0.10) and r["tasa_decision"] == pytest.approx(6 / 96)
    assert r["cota_total"] == pytest.approx(cota_superior(10, 100))
    assert falso_rechazo([Estado.SIN_UMBRAL] * 3) == dict(n=3, sin_umbral=True)


def test_recorrer_cruza_limites_y_trunca_en_la_prueba_fija():
    from golillas import estadistica

    s = estadistica.SPRT(0.005, 0.02, 4.48, -5.18, 523, 5)
    zd = math.log(0.98 / 0.995)
    n_acepta = math.ceil(-5.18 / zd)  # sin perdidas, acepta al cruzar b
    assert s.recorrer([False] * 600) == ("acepta", n_acepta, 0)
    assert s.recorrer([True] * 10)[0] == "rechaza"
    assert s.recorrer([False] * 10) == ("sin decisión", 10, 0)
    largo = estadistica.SPRT(0.005, 0.02, 99, -99, 523, 5)  # sin límites: decide la prueba fija
    assert largo.recorrer([True] * 5 + [False] * 600) == ("acepta", 523, 5)
    assert largo.recorrer([True] * 6 + [False] * 600) == ("rechaza", 523, 6)


# ---------------------------------------------------------------- #32: valores conocidos del ADR 0024 y de la v7
def test_sprt_calibrado_del_requisito_tiene_los_limites_y_riesgos_del_adr_0024():
    from golillas.estadistica import calibrar_sprt

    s = calibrar_sprt(0.005, 0.02)
    assert (s.n_max, s.c_max) == (523, 5)
    assert s.a == pytest.approx(4.48, abs=5e-3) and s.b == pytest.approx(-5.18, abs=5e-3)
    al, be = s.riesgos()
    assert al <= 0.05 and be <= 0.05 and al > 0.049 and be > 0.049  # calibrado: justo bajo lo nominal
    assert s.exacto(0.005)[1] == pytest.approx(471.6, abs=0.1)  # malas promedio, tabla de sprt_exacto.csv
    v7 = calibrar_sprt(0.02, 0.05)
    assert (v7.a, v7.b) == pytest.approx((4.33, -4.49), abs=5e-3)


def test_sprt_wald_aprox_casos_limite_y_cercania_con_el_exacto():
    from golillas.estadistica import SPRT, sprt_wald_aprox

    s = SPRT.wald(0.02, 0.05)
    acepta0, malas0 = sprt_wald_aprox(0.0, 0.02, 0.05, s.a, s.b)
    assert acepta0 == 1.0 and malas0 == pytest.approx(s.b / math.log(0.95 / 0.98))
    h0 = 0.0198  # p con esperanza del paso ≈ 0: usa la rama h = 0
    p_h0 = (math.log(0.95 / 0.98)) / (math.log(0.95 / 0.98) - math.log(0.05 / 0.02))
    a_h0, _ = sprt_wald_aprox(p_h0, 0.02, 0.05, s.a, s.b)
    assert a_h0 == pytest.approx(s.a / (s.a - s.b), abs=1e-6) and h0 > 0
    for p, tol in ((0.02, 0.03), (0.05, 0.03)):  # la aproximación ignora el exceso: cerca, no igual
        assert sprt_wald_aprox(p, 0.02, 0.05, s.a, s.b)[0] == pytest.approx(
            s.exacto(p)[0] if p == 0.02 else s.exacto(p)[0], abs=tol)
    assert sprt_wald_aprox(0.02, 0.02, 0.05, s.a, s.b)[0] == pytest.approx(0.95, abs=0.01)  # 1 − α de Wald


def test_repetir_sprt_con_malas_reales():
    from golillas.estadistica import SPRT, repetir_sprt

    s = SPRT.wald(0.005, 0.02, n_max=523, c_max=5)
    r = repetir_sprt([True, True, True, True] + [False] * 5, 0.005, 0.02, s.a, s.b)
    assert r["decision"] == "rechaza" and r["en_mala"] <= 4 and r["perdidas_al_decidir"] == r["en_mala"]
    r = repetir_sprt([False] * 1000, 0.005, 0.02, s.a, s.b)
    assert r["decision"] == "acepta" and r["perdidas_al_decidir"] == 0
    r = repetir_sprt([False] * 5, 0.005, 0.02, s.a, s.b)
    assert r["decision"] == "sin decisión" and np.isnan(r["en_mala"])
    # coincide con SPRT.recorrer cuando la decisión llega antes del tope
    seq = [False] * 30 + [True] * 6
    d, n, perd = SPRT(0.005, 0.02, s.a, s.b, 523, 5).recorrer(seq)
    assert (r2 := repetir_sprt(seq, 0.005, 0.02, s.a, s.b))["decision"] == d and r2["en_mala"] == n


def test_n_cero_fallas_y_plan_fijo_del_adr_0022():
    from golillas.estadistica import n_cero_fallas, plan_fijo, sprt_promedio

    assert n_cero_fallas(0.02) == 149 == n_minimo(0.02, 0)
    assert n_cero_fallas(0.005) == n_minimo(0.005, 0) == 598
    n, c = plan_fijo(0.02, 0.05)
    assert p_aceptar(n, c, 0.02) >= 0.95 and p_aceptar(n, c, 0.05) <= 0.05
    assert not any(p_aceptar(n - 1, k, 0.02) >= 0.95 and p_aceptar(n - 1, k, 0.05) <= 0.05 for k in range(n))
    m0, m1 = sprt_promedio(0.02, 0.05)  # Wald: bastante menos que la prueba fija
    assert 0 < m0 < n and 0 < m1 < n
    with pytest.raises(ValueError):
        plan_fijo(0.5, 0.5001)


def test_plan_sin_solucion_dentro_de_n_max():
    with pytest.raises(ValueError, match="no hay plan"):
        plan(0.0, 0.02, n_max=10)


def test_cota_superior_con_k_igual_n_es_1_y_bilateral_borde():
    assert intervalo_bilateral(0, 10)[0] == 0.0 and intervalo_bilateral(10, 10)[1] == 1.0
    assert all(np.isnan(intervalo_bilateral(0, 0)))
    assert n_minimo(0.02, 2) == 313
