"""e16: el sistema simulado con los puntajes de e13 (#24): latencia, tasas del detector, plazo y capacidad."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experimentos"))

import e16_sistema as e16  # noqa: E402

from golillas.linea import Pieza  # noqa: E402


def _piezas(retira_malas, retira_buenas):
    """Piezas de prueba: las malas con la decisión `retira_malas` (lista de bool) y las buenas con `retira_buenas`."""
    return pd.DataFrame(dict(mala=[True] * len(retira_malas) + [False] * len(retira_buenas),
                             retira=list(retira_malas) + list(retira_buenas)))


def test_la_latencia_es_la_p95_si_el_csv_la_trae_y_si_no_la_mediana():
    assert e16.latencia(pd.Series(dict(ms_cpu=40.0, ms_cpu_p95=90.0))) == (90.0, "p95")
    assert e16.latencia(pd.Series(dict(ms_cpu=40.0))) == (40.0, "mediana")
    assert e16.latencia(pd.Series(dict(ms_cpu=40.0, ms_cpu_p95=np.nan))) == (40.0, "mediana")


def test_las_tasas_del_detector_solo():
    t = e16.tasas_detector(_piezas([True, True, False, False], [True, False, False, False, False]))
    assert t["det_malas_pasan"] == 0.5 and t["det_buenas_retiradas"] == 0.2
    assert t["n_malas_prueba"] == 4 and t["n_buenas_prueba"] == 5


def test_la_vision_recorre_las_piezas_de_cada_clase_sin_sorteo_con_reemplazo():
    vision = e16.vision_desde(_piezas([True, False], [False, False, True, False]), ms=25.0)
    rng = np.random.default_rng(0)
    malas = [vision(Pieza(0, True, 0.0), rng) for _ in range(4)]
    assert {m[1] for m in malas} == {25.0}
    assert sum(m[0] for m in malas) == 2  # dos vueltas completas: la mitad retira
    buenas = [vision(Pieza(0, False, 0.0), rng)[0] for _ in range(4)]
    assert sum(buenas) == 1


def test_plazo_y_capacidad_son_limites_distintos():
    assert e16.limite(ms=300, plazo_ms=250, t_captura_ms=5, perdida_plazo=1.0) == "plazo"
    assert e16.limite(ms=100, plazo_ms=250, t_captura_ms=5, perdida_plazo=0.5) == "capacidad"
    assert e16.limite(ms=100, plazo_ms=250, t_captura_ms=5, perdida_plazo=0.0) == "ninguno"


def test_un_detector_perfecto_y_rapido_pasa_igual_por_la_linea_y_uno_lento_pierde_todo_por_plazo():
    perfecto = _piezas([True] * 20, [False] * 80)
    r = e16.correr(perfecto, ms=20.0, v0=250, n=1, estrategia="encoder", semilla=1)
    assert r["sis_malas_pasan"] == 0.0 and r["sis_buenas_retiradas"] == 0.0 and r["limite"] == "ninguno"
    lento = e16.correr(perfecto, ms=2000.0, v0=250, n=4, estrategia="encoder", semilla=1)  # plazo = 1 s
    assert lento["limite"] == "plazo" and lento["sis_malas_pasan"] == 1.0 and lento["perd_plazo"] == 1.0
    assert lento["perd_no_vistas"] == 0.0  # el detector las veía todas: se pierden por plazo, no por detección


def test_mas_trabajadores_arreglan_la_capacidad_pero_no_el_plazo():
    perfecto = _piezas([True] * 20, [False] * 80)
    # 600 ms con la cinta a 250 mm/s: el plazo es 1.000 ms y llegan ~2,9 piezas/s: 1 trabajador no da abasto
    uno = e16.correr(perfecto, ms=600.0, v0=250, n=1, estrategia="encoder", semilla=2)
    cuatro = e16.correr(perfecto, ms=600.0, v0=250, n=4, estrategia="encoder", semilla=2)
    assert uno["limite"] == "capacidad" and uno["sis_malas_pasan"] > 0.5
    assert cuatro["limite"] == "ninguno" and cuatro["sis_malas_pasan"] == 0.0


def test_el_sufijo_elige_los_csv_de_e13(tmp_path, monkeypatch):
    monkeypatch.setattr(e16, "RESULTADOS", tmp_path)
    pd.DataFrame(dict(conjunto=["c"], metodo=["m"], ms_cpu=[5.0])).to_csv(tmp_path / "e13_metodos_v8.csv", index=False)
    pd.DataFrame(dict(conjunto=["c"], metodo=["m"], mala=[True], retira=[True])).to_csv(
        tmp_path / "e13_metodos_puntajes_v8.csv", index=False)
    m, p = e16.leer("_v8")
    assert m.ms_cpu.iloc[0] == 5.0 and bool(p.retira.iloc[0])


def test_la_tabla_trae_una_fila_por_conjunto_metodo_velocidad_y_trabajadores():
    metodos = pd.DataFrame(dict(conjunto=["c"] * 2, metodo=["a", "sin_ms"], ms_cpu=[10.0, np.nan]))
    puntajes = pd.DataFrame(dict(conjunto=["c"] * 20, metodo=["a"] * 10 + ["sin_ms"] * 10,
                                 mala=[True, False] * 10, retira=[True, False] * 10))
    T = e16.tabla(metodos, puntajes, "encoder", velocidades=[100, 250], trabajadores=(1, 4))
    assert len(T) == 4 and set(T.metodo) == {"a"} and set(T.fuente_ms) == {"mediana"}
