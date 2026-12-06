"""e13 con métodos falsos y piezas sintéticas: fases, latencia, semillas, vistas y humo (#8, #18, #20, #22)."""

import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experimentos"))

import e13_estado_del_arte as e13  # noqa: E402

from golillas.conjuntos import Pieza  # noqa: E402

PER = dict(clasica_aplica=True, vista_arriba=1, mide=1.0)


def _piezas(n, grupo, malas=False, base=0):
    """Pieza i: dos vistas de gris distinto; las «malas» (mitad) tienen el gris alto."""
    out = []
    for i in range(n):
        mala = malas and i % 2 == 0
        g = 200 if mala else 20 + (i * 7) % 30
        out.append(Pieza(f"{grupo}{base + i}", [np.full((8, 8, 3), 5, np.uint8), np.full((8, 8, 3), g, np.uint8)],
                         mala, "raya" if mala else "ninguno", grupo))
    return out


@pytest.fixture
def datos(monkeypatch):
    monkeypatch.setattr(e13, "particion", lambda c: (_piezas(6, "ajusta"), _piezas(200, "calibra", base=1000),
                                                      _piezas(20, "prueba", malas=True, base=200)))
    monkeypatch.setattr(e13, "N_LATENCIA", 4)


class Falso:
    """Puntúa con el gris de su última vista (más alto = más raro); puede fallar en una fase."""

    llamadas = []

    def __init__(self, nombre, per=None, falla=None, semilla=None, **kw):
        self.falla, self.semilla, self.vistas_vistas, self.sin_medir = falla, semilla, [], 0
        Falso.llamadas.append((nombre, semilla))
        self.info = {}

    def ajustar(self, piezas):
        if self.falla == "ajuste":
            raise RuntimeError("no ajusta")
        return self

    def puntajes_vistas(self, piezas):
        self.vistas_vistas.append(len(piezas[0].vistas))
        return np.array([[float(v.mean()) + (self.semilla or 0) * 0.01 * k for k, v in enumerate(p.vistas)]
                         for p in piezas])

    def una_pieza(self, pieza):
        if self.falla == "una_pieza":
            raise RuntimeError("latencia rota")
        return 0.0


def _usar(monkeypatch, **kw):
    Falso.llamadas = []
    monkeypatch.setattr(e13, "crear", lambda nombre, per=None, **o: Falso(nombre, per, **{**kw, **o}))


def test_si_solo_falla_la_latencia_se_conservan_las_metricas_de_deteccion(datos, monkeypatch):
    _usar(monkeypatch, falla="una_pieza")
    T, P, D, V, E = e13.evaluar("manta_red_washer", PER, decide=True, metodos=("padim",))
    (f,) = T
    assert f["estado"] == "error_latencia" and "latencia rota" in f["error_latencia"]
    assert np.isnan(f["error"]) and np.isnan(f["error_ajuste"])  # `error` solo cuenta lo que invalida la detección
    assert np.isnan(f["ms_cpu"]) and np.isnan(f["ms_cpu_p95"]) and np.isnan(f["cap_teorica_n1_pzs_s"])
    assert f["malas"] == 10 and f["falsas"] == 0 and f["auc"] == 1.0  # las métricas siguen ahí
    assert len(P) == 20


def test_un_fallo_de_ajuste_queda_en_su_fase_y_no_frena_a_los_demas(datos, monkeypatch):
    Falso.llamadas = []
    monkeypatch.setattr(e13, "crear", lambda n, per=None, **o: Falso(n, per, falla="ajuste" if n == "padim" else None,
                                                                      **o))
    T, *_ = e13.evaluar("manta_red_washer", PER, decide=False, metodos=("padim", "patchcore"))
    assert T[0]["estado"] == "error_ajuste" and T[0]["error"].startswith("ajuste:") and "malas" not in T[0]
    assert T[1]["estado"] == "ok" and T[1]["malas"] == 10


def test_latencias_restaura_los_hilos_aunque_falle(monkeypatch):
    original = torch.get_num_threads()
    try:
        torch.set_num_threads(2)

        class Roto:
            def en_cpu(self):
                return self

            def una_pieza(self, p):
                raise RuntimeError("falla en mitad de la medición")

        with pytest.raises(RuntimeError):
            e13.latencias(Roto(), "padim", _piezas(4, "ajusta"))
        assert torch.get_num_threads() == 2
        e13.latencias(Falso("padim"), "padim", _piezas(4, "ajusta"))  # y también si todo sale bien
        assert torch.get_num_threads() == 2
    finally:
        torch.set_num_threads(original)


def test_sin_memoria_en_la_gpu_igual_se_mide_la_cpu(monkeypatch):
    """anomalydino agotaba la GTX 1060 al medir la GPU y quedaba sin la latencia de CPU, que es la que decide."""
    monkeypatch.setattr(e13.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(e13.torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(e13.torch.cuda, "empty_cache", lambda: None)

    class SoloCpu:
        en_gpu = True

        def en_cpu(self):
            c = SoloCpu()
            c.en_gpu = False
            return c

        def una_pieza(self, p):
            if self.en_gpu:
                raise torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.83 GiB")

    lat = e13.latencias(SoloCpu(), "anomalydino", _piezas(4, "ajusta"))
    assert lat["gpu"] is None and "out of memory" in lat["error_gpu"] and lat["cpu"]["n"] == 4
    c = e13.columnas_latencia(lat)
    assert np.isfinite(c["ms_cpu"]) and np.isnan(c["ms_gpu"]) and "out of memory" in c["error_latencia_gpu"]


def test_la_latencia_guarda_percentiles_y_la_capacidad_es_teorica(datos, monkeypatch):
    _usar(monkeypatch)
    T, *_ = e13.evaluar("manta_red_washer", PER, decide=True, metodos=("padim",))
    f = T[0]
    assert f["ms_cpu"] <= f["ms_cpu_p95"] <= f["ms_cpu_p99"] <= f["ms_cpu_max"]
    assert f["n_latencia"] == 4 and f["hilos_latencia"] == e13.HILOS
    assert f["cap_teorica_n4_pzs_s"] == pytest.approx(4 * f["cap_teorica_n1_pzs_s"])
    assert f["piezas_min_cpu_teorica_serie"] == pytest.approx(60 * f["cap_teorica_n1_pzs_s"])
    assert "piezas_min_cpu" not in f


def test_percentiles():
    p = e13.percentiles(list(range(1, 101)))
    assert (p["p50"], p["max"], p["n"]) == (50.5, 100.0, 100)
    assert p["p95"] == pytest.approx(95.05) and p["p99"] == pytest.approx(99.01)


def test_semillas_repiten_los_metodos_con_azar_y_resumen_da_media_y_rango(datos, monkeypatch):
    _usar(monkeypatch)
    T, P, D, V, E = e13.evaluar("manta_red_washer", PER, decide=False, metodos=("clasica_4", "padim", "winclip"),
                                semillas=(0, 1, 2))
    assert sorted((r["metodo"], r["semilla"]) for r in E) == [("padim", 0), ("padim", 1), ("padim", 2)]
    assert [s for n, s in Falso.llamadas if n == "padim"] == [0, 1, 2]
    assert all(s is None for n, s in Falso.llamadas if n == "clasica_4")  # la clásica no recibe semilla
    R = e13.resumen_semillas(E)
    assert list(R.metodo) == ["padim"] and R.n_semillas[0] == 3
    for c in ("sensibilidad", "falsa_alarma", "auc"):
        assert R[f"{c}_min"][0] <= R[f"{c}_media"][0] <= R[f"{c}_max"][0]


def test_con_1_vista_la_ia_usa_la_vista_de_arriba_y_la_clasica_las_dos(datos, monkeypatch):
    vistos = {}

    def crear(nombre, per=None, **o):
        vistos[nombre] = f = Falso(nombre, per, **o)
        return f

    monkeypatch.setattr(e13, "crear", crear)
    monkeypatch.setattr(e13, "VISTAS", 1)
    T, P, D, V, E = e13.evaluar("manta_red_washer", PER, decide=False, metodos=("clasica_4", "padim"))
    assert set(vistos["padim"].vistas_vistas) == {1} and set(vistos["clasica_4"].vistas_vistas) == {2}
    assert [t["vistas"] for t in T] == [1, 1] and "s_v1" not in P[-1]  # la IA tiene una sola columna de vista
    assert {v["metodo"] for v in V} == {"clasica_4"}  # sin AUC por vista para la IA con una vista


def test_el_humo_no_abre_la_prueba_sellada_y_rotula_de_mentira_la_mitad(monkeypatch):
    pedidos = []

    def cargar(conjunto, grupo, n=None):
        pedidos.append((grupo, n))
        return _piezas(n or 300, grupo)

    monkeypatch.setattr(e13, "HUMO", True)
    monkeypatch.setattr(e13, "cargar", cargar)
    aj, ca, pr = e13.particion("manta_red_washer")
    assert (len(aj), len(ca), len(pr)) == (40, 200, 60)
    assert all(g != "prueba" for g, _ in pedidos)
    assert sum(p.mala for p in pr) == 30 and not any(p.mala for p in ca)


@pytest.fixture
def flujo(monkeypatch, tmp_path, datos):
    """Todo el flujo de `corrida()` sin anomalib ni datos: resultados y gráficos van a una carpeta temporal."""
    import types

    monkeypatch.setitem(sys.modules, "anomalib", types.SimpleNamespace(__version__="falso"))
    monkeypatch.setattr(e13, "RESULTADOS", tmp_path)
    monkeypatch.setattr(e13, "guardar", lambda fig, nombre: fig.savefig(tmp_path / nombre))
    monkeypatch.setattr(e13, "leer_perfil", lambda c: PER)
    monkeypatch.setattr(e13, "perfil", lambda c, piezas, guardar=False: PER)
    decisiones = []
    monkeypatch.setattr(e13, "decidir", lambda proceso, opcion, criterio, **d: decisiones.append((proceso, opcion)))
    _usar(monkeypatch)
    return tmp_path, decisiones


def test_la_corrida_completa_escribe_las_tablas_con_sufijo_y_las_semillas(flujo, monkeypatch):
    carpeta, decisiones = flujo
    monkeypatch.setattr(e13, "SUF", "_v8")
    monkeypatch.setattr(e13, "SUFIJO", "_v8")
    monkeypatch.setattr(e13, "SEMILLAS", (0, 1, 2))
    e13.corrida()
    e13.figuras()
    nombres = {f.name for f in carpeta.iterdir()}
    assert {"e13_metodos_v8.csv", "e13_metodos_puntajes_v8.csv", "e13_semillas_v8.csv", "e13_semillas_resumen_v8.csv",
            "e13_eleccion_v8.csv", "e13_eleccion_v8.json", "e13_metodos_v8.meta.json",
            "e13_estado_del_arte_v8.png"} <= nombres
    assert decisiones and decisiones[0][0] == "enfoque_v5_v8"  # no pisa la decisión de la v7
    S = e13.pd.read_csv(carpeta / "e13_semillas_v8.csv")
    assert set(S.semilla) == {0, 1, 2} and set(S.metodo) == set(e13.CON_AZAR)
    with pytest.raises(SystemExit, match="no pisa"):  # una segunda corrida única con el mismo sufijo se niega
        e13.corrida()


def test_el_humo_y_una_corrida_parcial_no_guardan_la_decision(flujo, monkeypatch):
    carpeta, decisiones = flujo
    monkeypatch.setattr(e13, "HUMO", True)
    monkeypatch.setattr(e13, "SUF", "_humo_v8")
    e13.corrida()
    assert decisiones == [] and (carpeta / "e13_metodos_humo_v8.csv").exists()
    monkeypatch.setattr(e13, "HUMO", False)
    monkeypatch.setattr(e13, "SUF", "_p")
    monkeypatch.setattr(e13, "SUFIJO", "_p")
    monkeypatch.setattr(e13, "SELECCION", ("padim", "winclip"))
    e13.corrida()
    info = e13.json.loads((carpeta / "e13_eleccion_p.json").read_text())
    assert decisiones == [] and info["parcial"] is True
    assert set(e13.pd.read_csv(carpeta / "e13_metodos_p.csv").metodo) == {"padim", "winclip"}
