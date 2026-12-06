"""e18: la tabla v7 → v8 rehace la decisión de e13 antes de calcular α = 3 % y se niega si no calza."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experimentos"))

import e18_v7_v8 as e18  # noqa: E402

from golillas.decision import umbral_conformal  # noqa: E402


def _escribir(dir_, alfa_prima=0.02, romper=False):
    rng = np.random.default_rng(0)
    cal_s = rng.normal(0, 1, 289)
    u = umbral_conformal(cal_s, alfa_prima)
    s = np.r_[rng.normal(3, 1, 20), rng.normal(0, 1, 40)]
    mala = np.r_[np.ones(20, bool), np.zeros(40, bool)]
    retira = s > u
    if romper:
        retira[0] = not retira[0]
    base = dict(conjunto="manta_red_washer", metodo="padim")
    pd.DataFrame({**base, "pieza": range(289), "s": cal_s}).to_csv(dir_ / "e13_metodos_calibra_v8.csv", index=False)
    pd.DataFrame({**base, "pieza": range(60), "mala": mala, "s": s, "umbral": u, "retira": retira}).to_csv(
        dir_ / "e13_metodos_puntajes_v8.csv", index=False)
    tp, fp = int((retira & mala).sum()), int((retira & ~mala).sum())
    fila = dict(**base, familia="sin_entrenamiento", aplica=True, estado="ok", umbral=u, alfa_prima=alfa_prima,
                malas=tp, n_malas=20, falsas=fp, n_buenas=40, auc=0.9, ms_cpu=190.0, ms_cpu_p95=195.0,
                clase_aiag="inaceptable")
    pd.DataFrame([fila]).to_csv(dir_ / "e13_metodos_v8.csv", index=False)
    pd.DataFrame([dict(**base, malas=tp, falsas=fp, auc=0.9, ms_cpu=190.0, clase_aiag="inaceptable")]).to_csv(
        dir_ / "e13_metodos.csv", index=False)
    pd.DataFrame([dict(**base, n_semillas=3, sensibilidad_min=0.5, sensibilidad_max=0.6, falsa_alarma_min=0.0,
                       falsa_alarma_max=0.05, auc_min=0.88, auc_max=0.91)]).to_csv(
        dir_ / "e13_semillas_resumen_v8.csv", index=False)
    return cal_s, s, mala


def test_alfa_fijo_sale_de_los_puntajes_guardados(tmp_path, monkeypatch):
    cal_s, s, mala = _escribir(tmp_path)
    monkeypatch.setattr(e18, "RESULTADOS", tmp_path)
    df = e18.tabla("_v8")
    u3 = umbral_conformal(cal_s, 0.03)
    assert df.umbral_3.iloc[0] == pytest.approx(u3)
    assert df.malas_3.iloc[0] == int(((s > u3) & mala).sum()) and df.falsas_3.iloc[0] == int(((s > u3) & ~mala).sum())
    assert df.sens_min.iloc[0] == 0.5 and not df.cumple_3.iloc[0]


def test_se_niega_si_la_decision_rehecha_no_calza(tmp_path, monkeypatch):
    _escribir(tmp_path, romper=True)
    monkeypatch.setattr(e18, "RESULTADOS", tmp_path)
    with pytest.raises(AssertionError, match="no calza"):
        e18.tabla("_v8")
