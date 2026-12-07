"""e17: los híbridos se arman con los puntajes guardados, sin reentrenar (#14, ADR 0029)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experimentos"))
import e17_hibridos as e17  # noqa: E402

RNG = np.random.default_rng(0)


def _tablas(dir_, suf, metodos, conjunto="manta_red_washer", n_cal=300, n_b=40, n_m=20, vistas=5):
    T, P, C = [], [], []
    for m in metodos:
        T.append(dict(conjunto=conjunto, metodo=m, ms_cpu=10.0))
        clasica = m in e17.CLASICAS
        for i in range(n_cal):
            s = RNG.normal(size=vistas)
            C.append(dict(conjunto=conjunto, metodo=m, pieza=f"c{i}", s=s.max(),
                          **{f"s_v{k}": (s[k] if not clasica or k == 0 else np.nan) for k in range(vistas)}))
        for i in range(n_b + n_m):
            mala = i >= n_b
            s = RNG.normal(size=vistas) + (8.0 if mala and m == "superficial" else 0.0)
            P.append(dict(conjunto=conjunto, metodo=m, pieza=f"p{i}", mala=mala, defecto="raya" if mala else "good",
                          s=s.max(), **{f"s_v{k}": (s[k] if not clasica or k == 0 else np.nan) for k in range(vistas)}))
    for x, d in (("", T), ("_puntajes", P), ("_calibra", C)):
        pd.DataFrame(d).to_csv(dir_ / f"e13_metodos{x}{suf}.csv", index=False)


def test_hibridos_de_golillas_desde_puntajes_guardados(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(e17, "RESULTADOS", tmp_path)
    _tablas(tmp_path, "_v8", ["clasica_v3_6", "superficial", "dinomaly"])
    monkeypatch.setattr(sys, "argv", ["e17", "--golillas"])
    e17.golillas()
    R = pd.read_csv(tmp_path / "e17_hibridos_v8.csv")
    assert set(R.hibrido) == set(e17.HIBRIDOS)
    # la superficial ve todas las malas: los dos híbridos las retiran
    assert (R.detectadas == 20).all()
    # Bonferroni conformal: con buenas como las que calibran, retira pocas (α = 3 %)
    assert (R.falsas <= 6).all()
    assert (R.ms_serie == [20.0, 30.0]).all()


def test_brazo_de_1_vista_toma_las_clasicas_de_la_corrida_de_5(tmp_path, monkeypatch):
    monkeypatch.setattr(e17, "RESULTADOS", tmp_path)
    _tablas(tmp_path, "_v8", ["clasica_v3_6", "superficial", "dinomaly"])
    _tablas(tmp_path, "_v8_1vista", ["dinomaly"], vistas=1)
    monkeypatch.setattr(sys, "argv", ["e17", "--golillas", "--sufijo", "_v8_1vista"])
    e17.golillas()
    R = pd.read_csv(tmp_path / "e17_hibridos_v8_1vista.csv")
    assert len(R) == 2 and (R.sufijo == "_v8_1vista").all()


def test_reemplaza_toma_un_metodo_de_su_corrida_repetida(tmp_path, monkeypatch):
    """Dinomaly de 1 vista falló por CUBLAS y se repitió con --sufijo _v8_1vista_dinomaly (ADR 0029)."""
    monkeypatch.setattr(e17, "RESULTADOS", tmp_path)
    _tablas(tmp_path, "_v8", ["clasica_v3_6", "superficial", "dinomaly"])
    _tablas(tmp_path, "_v8_1vista", ["dinomaly"], vistas=1)
    _tablas(tmp_path, "_v8_1vista_dinomaly", ["dinomaly"], vistas=1)
    T = pd.read_csv(tmp_path / "e13_metodos_v8_1vista_dinomaly.csv").assign(ms_cpu=500.0)
    T.to_csv(tmp_path / "e13_metodos_v8_1vista_dinomaly.csv", index=False)
    monkeypatch.setattr(sys, "argv", ["e17", "--golillas", "--sufijo", "_v8_1vista",
                                      "--reemplaza", "dinomaly=_v8_1vista_dinomaly"])
    e17.golillas()
    R = pd.read_csv(tmp_path / "e17_hibridos_v8_1vista.csv").set_index("hibrido")
    assert R.loc["hibrido_completo", "ms_serie"] == 520.0  # 10 + 10 de las clásicas + 500 de la repetida
    assert R.loc["hibrido_completo", "reemplazos"] == "dinomaly=_v8_1vista_dinomaly"
