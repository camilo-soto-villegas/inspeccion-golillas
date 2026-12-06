"""#14: fusión Bonferroni conformal de detectores con puntajes ya guardados (sin MANTA ni modelos)."""

import numpy as np
import pytest

from golillas import fusion
from golillas.decision import Estado, umbral_conformal
from golillas.estadistica import alfa_con_no_medidas

CAL = np.arange(1.0, 20.0)  # 19 buenas: con α = 0,1 el umbral es el puntaje ⌈20·0,9⌉ = 18


def test_umbral_con_valores_conocidos():
    u = fusion.umbral_componente(CAL, 0.1, corregir_no_medidas=False)
    assert u.umbral == 18.0 and u.alfa_prima == 0.1 and u.no_medidas == 0 and u.n == 19
    assert u.umbral == umbral_conformal(CAL, 0.1)


def test_las_no_medidas_bajan_alfa_y_no_calibran():
    cal = np.r_[CAL, np.inf, np.nan]  # 2 de 21 no medidas
    u = fusion.umbral_componente(cal, 0.1)
    assert u.no_medidas == 2 and u.n == 21
    assert u.alfa_prima == pytest.approx(alfa_con_no_medidas(0.1, 2, 21)) and u.alfa_prima < 0.1
    assert u.umbral == umbral_conformal(CAL, u.alfa_prima)  # las 19 medidas son las que calibran
    assert u.umbral >= 18.0  # alfa menor, umbral igual o mayor


def test_bonferroni_reparte_alfa_entre_los_componentes():
    f = fusion.calibrar({"a": CAL, "b": CAL}, 0.2, corregir_no_medidas=False)
    assert f.k == 2 and f.alfa == 0.2
    assert all(u.alfa_componente == pytest.approx(0.1) for u in f.umbrales)
    assert [u.umbral for u in f.umbrales] == [18.0, 18.0]


def test_decide_estados_y_quien_disparo():
    f = fusion.calibrar({"a": CAL, "b": CAL * 10}, 0.2, corregir_no_medidas=False)  # umbrales 18 y 180
    r = f.decidir([[5, 19, 5, np.nan, 5, 100], [50, 50, 181, 50, np.inf, 1000]])
    E = Estado
    assert list(r.estados) == [E.APROBADA, E.RETIRAR, E.RETIRAR, E.NO_EVALUABLE, E.NO_EVALUABLE, E.RETIRAR]
    assert [r.culpables(i) for i in range(6)] == [[], ["a"], ["b"], ["a"], ["b"], ["a", "b"]]
    assert list(r.retiradas) == [False, True, True, True, True, True]
    assert r.cuantos() == {"a": 3, "b": 3}
    assert list(r.no_medida[:, 0]) == [False, False, False, True, False, False]


def test_un_puntaje_justo_en_el_umbral_se_aprueba_y_uno_mas_se_retira():
    f = fusion.calibrar({"a": CAL}, 0.1, corregir_no_medidas=False)
    r = f.decidir([[18.0, 18.0001]])
    assert list(r.estados) == [Estado.APROBADA, Estado.RETIRAR]


def test_sin_umbral_no_aprueba_nada():
    # α/K = 0,01 < 1/(19+1): no hay umbral conformal
    f = fusion.calibrar({"a": CAL, "b": CAL}, 0.02, corregir_no_medidas=False)
    assert all(np.isinf(u.umbral) for u in f.umbrales)
    r = f.decidir([[0.0, 1.0], [0.0, 1.0]])
    assert all(e is Estado.SIN_UMBRAL for e in r.estados) and r.retiradas.all()


def test_no_evaluable_nunca_se_aprueba_aunque_el_otro_componente_sea_perfecto():
    f = fusion.calibrar({"a": CAL, "b": CAL}, 0.2, corregir_no_medidas=False)
    r = f.decidir([[0.0], [np.nan]])
    assert r.estados[0] is Estado.NO_EVALUABLE and r.retiradas[0] and r.culpables(0) == ["b"]


def test_menos_infinito_tambien_cuenta_como_no_medido():
    f = fusion.calibrar({"a": CAL}, 0.1, corregir_no_medidas=False)
    assert f.decidir([[-np.inf]]).estados[0] is Estado.NO_EVALUABLE


def test_fusionar_en_un_paso_y_errores_de_forma():
    r = fusion.fusionar({"a": CAL, "b": CAL}, {"a": [1.0, 99.0], "b": [1.0, 1.0]}, 0.2, corregir_no_medidas=False)
    assert list(r.estados) == [Estado.APROBADA, Estado.RETIRAR]
    with pytest.raises(ValueError, match="mismos componentes"):
        fusion.fusionar({"a": CAL}, {"b": [1.0]}, 0.1)
    with pytest.raises(ValueError, match="alineados"):
        fusion.calibrar({"a": CAL, "b": CAL[:5]}, 0.1)
    with pytest.raises(ValueError, match="alfa"):
        fusion.calibrar({"a": CAL}, 0.0)
    with pytest.raises(ValueError, match="al menos un"):
        fusion.calibrar({}, 0.1)
    with pytest.raises(ValueError, match="componentes"):
        fusion.calibrar({"a": CAL}, 0.1).decidir([[1.0], [1.0]])


def test_puntaje_pieza_toma_el_maximo_y_no_perdona_una_vista_no_medida():
    S = np.array([[1.0, 3.0, 2.0], [1.0, np.nan, 2.0], [np.inf, 0.0, 0.0]])
    p = fusion.puntaje_pieza(S)
    assert p[0] == 3.0 and np.isinf(p[1]) and np.isinf(p[2])
    assert list(fusion.puntaje_pieza([1.0, 2.0])) == [1.0, 2.0]  # un vector es una vista


def test_falso_rechazo_independiente_es_menor_que_alfa():
    assert fusion.falso_rechazo_independientes(0.1, 1) == pytest.approx(0.1)
    assert fusion.falso_rechazo_independientes(0.1, 3) == pytest.approx(1 - 0.9666666666666667**3)
    assert fusion.falso_rechazo_independientes(0.1, 3) < 0.1


def test_latencia_en_serie_es_la_suma_y_en_paralelo_el_maximo():
    lat = [4.2, 9.2, 120.0]
    assert fusion.latencia_serie(lat) == pytest.approx(133.4)
    assert fusion.latencia_paralelo(lat) == 120.0
    assert fusion.latencia_serie([7.0]) == fusion.latencia_paralelo([7.0]) == 7.0
    for malo in ([], [-1.0], [np.nan], [np.inf]):
        with pytest.raises(ValueError):
            fusion.latencia_serie(malo)


# --- la garantía por simulación -----------------------------------------------------------------------------------

def _falso_rechazo(rho, k, alfa, n, reps, n_prueba, p_no_medida=0.0, corregir=True, semilla=0):
    """Falso rechazo marginal de la fusión con K puntajes gaussianos de correlación `rho` (cópula gaussiana).

    Cada repetición calibra con n buenas nuevas y prueba con n_prueba buenas nuevas; devuelve (tasa, error estándar).
    """
    rng = np.random.default_rng(semilla)
    cov = np.full((k, k), rho) + (1 - rho) * np.eye(k)
    L = np.linalg.cholesky(cov)
    tasas = np.empty(reps)
    for r in range(reps):
        Z = rng.standard_normal((n + n_prueba, k)) @ L.T
        Z[rng.random(Z.shape) < p_no_medida] = np.inf  # una no medida es independiente del puntaje
        nombres = [f"c{j}" for j in range(k)]
        f = fusion.calibrar({nm: Z[:n, j] for j, nm in enumerate(nombres)}, alfa, corregir_no_medidas=corregir)
        res = f.decidir([Z[n:, j] for j in range(k)])
        tasas[r] = res.retiradas.mean()
    return tasas.mean(), tasas.std(ddof=1) / np.sqrt(reps)


@pytest.mark.parametrize("rho", [0.0, 0.6, 0.95])
def test_garantia_falso_rechazo_menor_o_igual_a_alfa(rho):
    """Cota de la unión: P(falso rechazo) ≤ α sin importar la correlación (tolerancia: 4 errores estándar de MC)."""
    alfa, k = 0.10, 3
    tasa, ee = _falso_rechazo(rho, k, alfa, n=99, reps=1500, n_prueba=40, corregir=False)
    assert tasa <= alfa + 4 * ee, (tasa, ee)
    if rho == 0.0:  # independientes: casi exacto 1 − (1 − α/K)^K y no trivialmente bajo
        kk = int(np.ceil(100 * (1 - alfa / k) - 1e-9))  # umbral conformal con n = 99: el puntaje kk de 99
        esperado = fusion.falso_rechazo_independientes((100 - kk) / 100 * k, k)  # falso rechazo exacto por componente
        assert abs(tasa - esperado) <= 4 * ee + 0.002 and tasa > 0.08
    if rho == 0.95:  # casi un solo detector: la unión es muy conservadora y queda cerca de α/K
        assert tasa < alfa * 0.6


def test_garantia_con_no_medidas_y_correccion():
    """Con 1 % de no medidas por componente el falso rechazo TOTAL (medidas y no medidas) sigue ≤ α.

    La corrección usa la cota de Clopper-Pearson de las no medidas por alguno de los componentes (la unión).
    """
    alfa = 0.10
    tasa, ee = _falso_rechazo(0.5, 3, alfa, n=1000, reps=300, n_prueba=60, p_no_medida=0.01, semilla=1)
    assert tasa > 0.01  # y hay umbral: no es la salida trivial «nada se aprueba»
    assert tasa <= alfa + 4 * ee, (tasa, ee)
    assert tasa < 1  # hay umbral


def test_la_correccion_es_por_la_union_y_deja_umbral_con_289_buenas_y_3_componentes():
    """e13 v8: 289 que calibran, α = 3 %, K = 3. Corregir por componente (α/K = 1 % contra la cota de 0/289 ≈ 1 %)
    dejaba sin umbral; por la unión, α' ≈ 2 % y cada componente usa ≈ 0,66 % (ADR 0029)."""
    cal = {c: np.arange(289.0) for c in "abc"}
    f = fusion.calibrar(cal, 0.03)
    assert all(np.isfinite(u.umbral) for u in f.umbrales)
    assert all(u.alfa_componente == pytest.approx(0.01) and u.alfa_prima < 0.0067 for u in f.umbrales)
    a_por_componente = fusion.umbral_componente(np.arange(289.0), 0.01)  # la corrección vieja, componente a componente
    assert a_por_componente.alfa_prima < 1 / 290 and np.isinf(a_por_componente.umbral)


def test_sin_la_correccion_las_no_medidas_pueden_pasar_de_alfa():
    """Sin corregir, 8 % de no medidas por componente con α = 10 % se pasa claramente: la corrección hace falta."""
    alfa = 0.10
    tasa, ee = _falso_rechazo(0.0, 3, alfa, n=300, reps=400, n_prueba=40, p_no_medida=0.08, corregir=False, semilla=2)
    assert tasa > alfa + 4 * ee, (tasa, ee)
