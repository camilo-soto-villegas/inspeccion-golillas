"""Siembra y presupuesto en pasos de los métodos de anomalib (#27, #29, #18), con modelos falsos en CPU.

anomalib no se instala en el CI: `Anomalib._nuevo` se reemplaza por un modelo que, como PaDiM y PatchCore,
gasta azar de torch al construirse (canales al azar) y al ajustarse (centros al azar).
"""

import math
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from golillas.metodos import ia  # noqa: E402


class _Red:
    def __init__(self, lit):
        self.lit, self.entrenando = lit, True

    def train(self):
        self.entrenando = True

    def eval(self):
        self.entrenando = False

    def __call__(self, x, global_step=None):
        f = x.mean((2, 3))[:, self.lit.canales]
        if self.entrenando:
            self.lit.banco.append(f)
            return None
        return SimpleNamespace(pred_score=torch.cdist(f, self.lit.centros).min(1).values)


class _Banco:
    """Hace lo que PaDiM al nacer (randperm) y lo que PatchCore al ajustar (randint del coreset)."""

    def __init__(self):
        self.canales = torch.randperm(3)[:2]
        self.banco, self.centros = [], None
        self.pre_processor = SimpleNamespace(transform=lambda x: x)
        self.model = _Red(self)

    def to(self, dev):
        return self

    def fit(self):
        b = torch.cat(self.banco)
        self.centros = b[torch.randint(len(b), (4,))]


def _piezas(n=12, semilla=7):
    rng = np.random.default_rng(semilla)
    return [SimpleNamespace(vistas=[rng.integers(0, 255, (8, 8, 3), dtype=np.uint8) for _ in range(2)])
            for _ in range(n)]


@pytest.fixture
def banco(monkeypatch):
    construidos = []

    def nuevo(self):
        ia.sembrar(self.semilla)
        construidos.append(1)
        return _Banco()

    monkeypatch.setattr(ia.Anomalib, "_nuevo", nuevo)
    return construidos


def _puntajes(semilla, antes=0):
    for _ in range(antes):  # otro método gastó azar de torch, de numpy y de random antes
        torch.rand(5), np.random.rand(3)
    m = ia.Anomalib("patchcore", dev="cpu", lote=4, semilla=semilla)
    torch.rand(antes + 1)  # y también entre construir y ajustar
    m.ajustar(_piezas())
    return m.puntajes_vistas(_piezas(5, 3))


def test_dos_ajustes_con_la_misma_semilla_dan_los_mismos_puntajes_sin_importar_el_orden(banco):
    a = _puntajes(0, antes=0)
    b = _puntajes(0, antes=7)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, _puntajes(1))  # otra semilla sí cambia el azar del modelo


def test_el_mismo_objeto_ajustado_dos_veces_repite_y_el_modelo_no_se_construye_de_mas(banco):
    m = ia.Anomalib("padim", dev="cpu", lote=4, semilla=3)
    assert len(banco) == 1  # PaDiM sortea canales al nacer: una sola construcción
    m.ajustar(_piezas())
    assert len(banco) == 1
    s1 = m.puntajes_vistas(_piezas(5, 3))
    m.ajustar(_piezas())  # un segundo ajuste parte de un modelo nuevo con la misma semilla
    assert len(banco) == 2
    assert np.array_equal(s1, m.puntajes_vistas(_piezas(5, 3)))
    assert m.info["semilla"] == 3


def test_sembrar_fija_random_numpy_y_torch():
    import random

    for _ in range(2):
        ia.sembrar(5)
    x = (random.random(), np.random.rand(), float(torch.rand(1)))
    ia.sembrar(5)
    assert x == (random.random(), np.random.rand(), float(torch.rand(1)))


# ---------------------------------------------------------------- Dinomaly: presupuesto en pasos
FINAL = 2e-4


class _Calendario:
    """Coseno de la tasa base a `final_value` en `total_iters` pasos, como WarmCosineScheduler."""

    def __init__(self, opt, base_value, final_value, total_iters, **_):
        self.opt, self.b, self.f, self.n, self.k = opt, base_value, final_value, total_iters, 0
        self._fijar()

    def _fijar(self):
        t = min(self.k, self.n) / self.n
        self.opt.param_groups[0]["lr"] = self.f + (self.b - self.f) * 0.5 * (1 + math.cos(math.pi * t))

    def step(self):
        self.k += 1
        self._fijar()


class _Dino:
    def __init__(self, oom_sobre=None):
        self.trainable_modules = torch.nn.Linear(3, 1)
        self.pre_processor = SimpleNamespace(transform=lambda x: x)
        self.oom_sobre, self.model = oom_sobre, self
        self.pasos_vistos = []

    def to(self, dev):
        return self

    def train(self):
        pass

    def eval(self):
        pass

    def __call__(self, x, global_step=None):
        if self.oom_sobre is not None and len(x) > self.oom_sobre:
            raise RuntimeError("CUDA out of memory")
        self.pasos_vistos.append(global_step)
        return self.trainable_modules(x.mean((2, 3))).pow(2).mean()


@pytest.fixture
def dino(monkeypatch):
    for nombre in ("anomalib", "anomalib.models", "anomalib.models.image", "anomalib.models.image.dinomaly"):
        monkeypatch.setitem(sys.modules, nombre, ModuleType(nombre))
    comp, ln = ModuleType("c"), ModuleType("l")
    comp.StableAdamW = lambda grupos, **kw: torch.optim.AdamW(grupos, **kw)
    comp.WarmCosineScheduler = _Calendario
    ln.TRAINING_CONFIG = dict(optimizer=dict(lr=1e-3), scheduler=dict(base_value=2e-3, final_value=FINAL),
                              trainer=dict(gradient_clip_val=0.1))
    monkeypatch.setitem(sys.modules, "anomalib.models.image.dinomaly.components", comp)
    monkeypatch.setitem(sys.modules, "anomalib.models.image.dinomaly.lightning_model", ln)
    creado = {}

    def nuevo(self):
        ia.sembrar(self.semilla)
        creado["m"] = _Dino(creado.get("oom_sobre"))
        return creado["m"]

    monkeypatch.setattr(ia.Anomalib, "_nuevo", nuevo)
    return creado


def test_dinomaly_da_exactamente_los_pasos_pedidos_y_termina_el_calendario(dino):
    m = ia.Anomalib("dinomaly", dev="cpu", lote=4, pasos=30).ajustar(_piezas())
    i = m.info
    assert (i["pasos_pedidos"], i["pasos"], i["lote"], i["lote_reducido"]) == (30, 30, 4, False)
    assert i["cortado_por_tiempo"] is False and "advertencia" not in i
    assert i["lr_final"] == pytest.approx(i["lr_final_esperado"]) == pytest.approx(FINAL)
    assert i["calendario_completo"] is True
    assert i["epocas"] == pytest.approx(30 * 4 / 24) and i["submuestra"] is False


def test_el_lote_reducido_por_memoria_se_registra_y_los_pasos_no_cambian(dino):
    dino["oom_sobre"] = 2
    m = ia.Anomalib("dinomaly", dev="cpu", lote=8, pasos=10).ajustar(_piezas())
    assert (m.info["lote_pedido"], m.info["lote"], m.info["lote_reducido"], m.info["pasos"]) == (8, 2, True, 10)
    assert m.info["epocas"] == pytest.approx(10 * 2 / 24)
    assert m.info["calendario_completo"] is True


def test_el_tope_de_tiempo_es_un_seguro_que_deja_una_advertencia_y_no_toca_el_calendario(dino):
    m = ia.Anomalib("dinomaly", dev="cpu", lote=4, pasos=1000, tope_s=0.0).ajustar(_piezas())
    i = m.info
    assert i["cortado_por_tiempo"] is True and i["pasos"] < 1000 and i["pasos_pedidos"] == 1000
    assert i["calendario_completo"] is False and i["lr_final"] > i["lr_final_esperado"]
    assert "advertencia" in i


def test_sin_tope_el_infinito_tampoco_corta(dino):
    m = ia.Anomalib("dinomaly", dev="cpu", lote=4, pasos=8, tope_s=float("inf")).ajustar(_piezas())
    assert m.info["pasos"] == 8 and m.info["tope_s"] is None
