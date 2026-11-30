"""Pruebas de regresión del inspector con las 21 fotos reales.

Ojo: la calibración se hizo con estas mismas 15 buenas, así que esto NO mide
exactitud (eso está en experimentos/e06_decision.py, dejando una fuera). Sirve para
detectar si un cambio de código rompe algo que funcionaba.
"""

import numpy as np
import pytest

from golillas.datos import cargar_reales
from golillas.inspector import Inspector


@pytest.fixture(scope="module")
def inspecciones():
    insp = Inspector()
    return [(m, insp.inspeccionar(m.imagen())) for m in cargar_reales()]


def test_las_21_fotos_reales_se_clasifican_como_su_etiqueta(inspecciones):
    errores = [m.id for m, r in inspecciones if r.aprobada == m.es_mala]
    assert errores == []
    for m, r in inspecciones:
        if not r.aprobada:
            assert r.razones, m.id


@pytest.mark.lento
def test_la_mediana_de_tiempo_por_foto_es_menor_que_250_ms(inspecciones):
    # depende de la máquina: el CI no la corre (#25); en local, holgada frente a norea-node
    assert np.median([r.ms_total for _, r in inspecciones]) < 250


def test_sin_umbral_el_inspector_no_aprueba_ninguna_foto():
    """#2: con `puntaje <= umbral`, un umbral ∞ aprobaba todo."""
    import json

    from golillas.decision import Estado
    from golillas.inspector import CALIBRACION

    cal = json.loads(CALIBRACION.read_text(encoding="utf-8"))
    cal["parametros"]["umbral"] = float("inf")
    insp = Inspector(cal)
    for m in cargar_reales()[:3]:
        r = insp.inspeccionar(m.imagen())
        assert r.estado is Estado.SIN_UMBRAL and not r.aprobada and r.razones


def test_una_foto_con_un_rasgo_sin_medir_queda_no_evaluable(monkeypatch):
    from golillas import inspector
    from golillas.decision import Estado

    calcular = inspector.rasgos.calcular

    def sin_un_rasgo(*a, **k):
        return calcular(*a, **k) | {"excentricidad": float("nan")}

    monkeypatch.setattr(inspector.rasgos, "calcular", sin_un_rasgo)
    m = next(m for m in cargar_reales() if not m.es_mala)
    r = Inspector().inspeccionar(m.imagen())
    assert r.estado is Estado.NO_EVALUABLE and not r.aprobada
    assert any("no se pudo medir excentricidad" in x for x in r.razones)
