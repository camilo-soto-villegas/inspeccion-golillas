"""Hash perceptual y vecina más cercana de golillas/fuga.py, con imágenes sintéticas (P2, #32)."""

import numpy as np
import pytest

from golillas.fuga import phash, resumir, vecina


def _vista(semilla, tam=64):
    return np.random.default_rng(semilla).integers(0, 255, (tam, tam, 3), dtype=np.uint8)


def test_phash_tiene_63_bits_y_es_igual_para_la_misma_imagen():
    h = phash(_vista(0))
    assert h.shape == (63,) and h.dtype == bool
    assert (h == phash(_vista(0))).all()
    assert (h == phash(_vista(0)[:, :, 0])).mean() > 0.5  # una imagen ya en gris también se acepta


def test_phash_distingue_imagenes_distintas_y_aguanta_un_ruido_chico():
    base = _vista(0, 128).astype(float)
    ruido = np.clip(base + np.random.default_rng(1).normal(0, 3, base.shape), 0, 255).astype(np.uint8)
    cerca = (phash(base.astype(np.uint8)) != phash(ruido)).sum()
    lejos = (phash(base.astype(np.uint8)) != phash(_vista(5, 128))).sum()
    assert cerca < lejos and lejos > 10


def test_vecina_encuentra_a_la_copia_con_distancia_cero():
    B = np.stack([np.stack([phash(_vista(10 * i + v)) for v in range(5)]) for i in range(6)])  # piezas × vistas × 63
    A = B[[3, 1]]
    d, j = vecina(A, B)
    assert list(j) == [3, 1] and np.allclose(d, 0)
    d2, _ = vecina(np.stack([np.stack([phash(_vista(900 + v)) for v in range(5)])]), B)
    assert d2[0] > 5


def test_resumir_sin_fuga_y_con_fuga():
    rng = np.random.default_rng(0)
    ref = rng.uniform(10, 30, 1000)
    sin = resumir(ref, rng.uniform(10, 30, 1000))
    assert sin["umbral_bits"] == pytest.approx(np.percentile(ref, 1)) and sin["p_binomial"] > 0.001
    con = resumir(ref, np.r_[rng.uniform(0, 8, 100), rng.uniform(10, 30, 900)])  # 100 copias casi exactas
    assert con["prueba_bajo_umbral"] >= 100 and con["p_binomial"] < 1e-10 and con["prueba_min"] < 8
    assert con["n_prueba"] == 1000
