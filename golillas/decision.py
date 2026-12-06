"""Proceso 6 · Decisión: ¿la golilla se aprueba o se retira?

Dos familias:
- De una clase: aprenden solo de golillas buenas ("así se ve lo normal") y retiran
  lo que se aleja. Es como se calibra en planta con piezas patrón.
- Supervisadas: aprenden de buenas y malas. Necesitan ejemplos de cada defecto.

Alcance (ADR 0020, docs/valores.md filas 39 y 40): `modelos()`, `Tolerancias` y el p = 0,999 de
`Mahalanobis` (χ² y Hotelling) son de las versiones 1 a 4 (e06 a e11 y el inspector de calibracion.json), que
reproducen los ADR 0011 a 0014. Desde e13 deciden `umbral_conformal`, `ic_exacto` y `clase_aiag`;
la clásica usa solo la distancia de `Mahalanobis`, y su umbral `t` no se usa. El inspector de
`calibracion.json` usa desde el 2026-12-06 `Mahalanobis(umbral="conformal")` (#28, ADR 0011).

Qué se hace con cada pieza lo dice `estados` (#2), la misma regla en el inspector y en e13: solo
`Estado.APROBADA` deja pasar una pieza; sin medir, con NaN o sin umbral, nunca se aprueba.
"""

from __future__ import annotations

from enum import StrEnum

import numpy as np
from scipy.stats import chi2, f
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, OneClassSVM
from sklearn.tree import DecisionTreeClassifier


def _limpio(X):
    X = np.asarray(X, float)
    return np.where(np.isfinite(X), X, 1e3)  # sin medición = muy anómalo


class Tolerancias:
    """Una banda por rasgo: mediana ± k·MAD de las buenas. Se retira si algún rasgo se sale."""

    una_clase = True

    def __init__(self, k: float = 6.0):
        self.k = k

    def fit(self, Xb, X=None, y=None):
        Xb = np.asarray(Xb, float)
        self.med = np.nanmedian(Xb, axis=0)
        mad = 1.4826 * np.nanmedian(np.abs(Xb - self.med), axis=0)
        self.esc = np.maximum(mad, 1e-3 * np.maximum(np.abs(self.med), 1e-3))
        return self

    def puntaje(self, X):
        z = np.abs(np.asarray(X, float) - self.med) / self.esc
        return np.where(np.isfinite(z), z, 1e3).max(axis=1)

    def predecir(self, X):
        return self.puntaje(X) > self.k

    def parametros(self):
        return dict(k=self.k, mediana=self.med.tolist(), escala=self.esc.tolist())

    def culpable(self, x, nombres):
        z = np.abs(np.asarray(x, float) - self.med) / self.esc
        z = np.where(np.isfinite(z), z, 1e3)
        return [nombres[i] for i in np.argsort(-z) if z[i] > self.k]


def _ajuste_n(n: int, d: int) -> float:
    """Razón g(n)/g(n−1) del factor de predicción de Hotelling, g(n) = (n+1)(n−1)/(n(n−d)).

    Los puntajes «sin ella» salen de modelos con n − 1 buenas, que estiman peor y puntúan más alto que el
    modelo final con n. La razón (≈ 0,975 con n = 15 y d = 4) los lleva a la escala del modelo con n.
    Con n ≤ d + 1 no hay corrección.
    """
    if n <= d + 1:
        return 1.0

    def g(m):
        return (m + 1) * (m - 1) / (m * (m - d))

    return g(n) / g(n - 1)


class Mahalanobis:
    """Distancia de Mahalanobis² a la nube de golillas buenas.

    Umbral "chi2": supone que la media y la covarianza se conocen exactas.
    Umbral "hotelling": región de predicción T² para una pieza NUEVA cuando media y
    covarianza se estimaron con solo n piezas: d(n+1)(n−1)/(n(n−d))·F(d, n−d).
    Con n = 14 y d = 4 el umbral sube de 18,5 a ≈ 63. Vale para la covarianza muestral insesgada; con
    StandardScaler + Ledoit-Wolf (lo que se usa aquí) queda unas 18 veces más conservador que lo
    declarado (#28): con n = 15 y d = 4 la falsa alarma real es 0,0056 % y no 0,1 %. Se conserva solo
    para reproducir los ADR 0011 a 0014.
    Umbral "conformal" (#28, ADR 0011, 2026-12-06): calibra el umbral con las propias buenas sin suponer
    nada de la forma del estimador. Cada buena se puntúa con un modelo ajustado SIN ella (dejar una fuera) y
    el umbral es el puntaje conformal de esos n puntajes (`umbral_conformal`), por la razón de escala
    n contra n − 1 (`_ajuste_n`). Con n buenas el menor α
    alcanzable es 1/(n+1): con 15 son 6,25 %, no el 0,1 % de p = 0,999. `alfa` por defecto es ese mínimo.
    """

    una_clase = True

    def __init__(self, p=0.999, umbral="chi2", alfa=None):
        self.p = p
        self.tipo = umbral
        self.alfa = alfa

    def fit(self, Xb, X=None, y=None):
        Xb = _limpio(Xb)
        n, d = Xb.shape
        self.sc, self.cov = self._ajustar(Xb)
        if self.tipo == "conformal":
            self.loo = self.puntajes_sin_ella(Xb)
            self.alfa = 1 / (n + 1) if self.alfa is None else self.alfa
            self.t = umbral_conformal(self.loo, self.alfa) * _ajuste_n(n, d)
            self.p = 1 - self.alfa
        elif self.tipo == "hotelling" and n > d:
            self.t = d * (n + 1) * (n - 1) / (n * (n - d)) * f.ppf(self.p, d, n - d)
        else:
            self.t = chi2.ppf(self.p, d)
        return self

    @staticmethod
    def _ajustar(Xb):
        sc = StandardScaler().fit(Xb)
        return sc, LedoitWolf().fit(sc.transform(Xb))

    def puntajes_sin_ella(self, Xb):
        """Mahalanobis² de cada buena con el modelo ajustado con las otras n − 1 (dejar una fuera)."""
        Xb = _limpio(Xb)
        out = []
        for i in range(len(Xb)):
            sc, cov = self._ajustar(np.delete(Xb, i, axis=0))
            out.append(float(cov.mahalanobis(sc.transform(Xb[i:i + 1]))[0]))
        return np.array(out)

    def puntaje(self, X):
        return self.cov.mahalanobis(self.sc.transform(_limpio(X)))

    def predecir(self, X):
        return self.puntaje(X) > self.t

    def parametros(self):
        return dict(media=self.sc.mean_.tolist(), escala=self.sc.scale_.tolist(),
                    centro=self.cov.location_.tolist(), precision=self.cov.precision_.tolist(),
                    umbral=float(self.t), p=self.p)


def umbral_conformal(puntajes, alfa: float) -> float:
    """Umbral conformal partido con una tasa de falsas alarmas α (Angelopoulos y Bates, §1 y apéndice D).

    Es el puntaje número ⌈(n+1)(1−α)⌉ de las n buenas de calibración, ordenadas de menor a mayor.
    Las buenas de calibración no pueden haber ajustado el modelo. Si una buena nueva viene del
    mismo montaje y lote, supera el umbral con probabilidad ≤ α. Si α < 1/(n+1), el umbral no
    existe y se devuelve ∞: `estados` lo marca SIN_UMBRAL y ninguna pieza se aprueba (#2). Los
    puntajes no finitos no calibran.
    """
    s = np.sort(np.asarray(puntajes, float))
    s = s[np.isfinite(s)]
    k = int(np.ceil((len(s) + 1) * (1 - alfa) - 1e-9))
    return float(s[k - 1]) if 1 <= k <= len(s) else float("inf")


def calibrar_conformal(cal: dict, rasgos) -> dict:
    """Calibración del inspector con el umbral conformal «dejar una fuera» (#28); el resto de `cal` queda igual.

    `rasgos`: tabla de `resultados/e05_rasgos.csv` (columnas `split`, `clase` y los rasgos de `cal`).
    """
    F = cal["rasgos"]
    reales = rasgos[rasgos.split == "real"]
    Xb = reales[reales.clase == "buena"][F].to_numpy(float)
    modelo = Mahalanobis(umbral="conformal").fit(Xb)
    nuevo = dict(cal)
    nuevo["modelo"] = "mahalanobis_conformal"
    nuevo["parametros"] = modelo.parametros()
    nuevo["explicacion"] = dict(mediana=Tolerancias(3).fit(Xb).med.tolist(),
                                escala=Tolerancias(3).fit(Xb).esc.tolist(), k=3)
    nuevo["origen"] = (f"{len(Xb)} golillas buenas reales (data/real/buenas); umbral conformal dejando una fuera, "
                       f"α = 1/{len(Xb) + 1} (#28)")
    return nuevo


class Estado(StrEnum):
    """Qué hace la línea con una pieza (#2). Solo APROBADA deja pasar la pieza.

    - APROBADA: todos los puntajes son finitos y el mayor no supera el umbral.
    - RETIRAR: el mayor puntaje supera el umbral.
    - NO_EVALUABLE: algún puntaje no es finito (la pieza no se pudo medir, o una vista dio NaN).
      Se retira y va a revisión: un error de medición nunca se convierte en aprobación.
    - SIN_UMBRAL: el umbral no es finito (la calibración no lo pudo fijar). El inspector no puede
      decidir y nada se aprueba; las tablas lo informan como «sin umbral», no como 0 detectadas.
    """

    APROBADA = "aprobada"
    RETIRAR = "retirar"
    NO_EVALUABLE = "no_evaluable"
    SIN_UMBRAL = "sin_umbral"

    @property
    def retira(self) -> bool:
        return self is not Estado.APROBADA


def estados(puntajes, umbral) -> np.ndarray:
    """Estado de cada pieza (arreglo de `Estado`).

    `puntajes`: un puntaje por pieza (1-D) o una fila por pieza y una columna por vista (2-D).
    Se decide en este orden: umbral no finito → SIN_UMBRAL; algún puntaje no finito → NO_EVALUABLE;
    el mayor puntaje > umbral → RETIRAR; si no, APROBADA. Así ni ∞ > ∞ ni NaN > u aprueban una pieza.
    """
    S = np.asarray(puntajes, float)
    S = S.reshape(1, 1) if S.ndim == 0 else S[:, None] if S.ndim == 1 else S
    u = float(umbral)
    finito = np.isfinite(S).all(1) & (S.shape[1] > 0)
    mayor = np.max(np.where(np.isfinite(S), S, -np.inf), axis=1, initial=-np.inf)
    e = np.empty(len(S), dtype=object)  # uno por uno: np.full convertiría el Estado en texto plano
    for i, (ok, m) in enumerate(zip(finito, mayor)):
        e[i] = (Estado.SIN_UMBRAL if not np.isfinite(u) else Estado.NO_EVALUABLE if not ok
                else Estado.RETIRAR if m > u else Estado.APROBADA)
    return e


def estado(puntajes_vistas, umbral) -> Estado:
    """Estado de una sola pieza con los puntajes de sus vistas (o con su único puntaje)."""
    return estados(np.ravel(np.asarray(puntajes_vistas, float))[None, :], umbral)[0]


def retiradas(est) -> np.ndarray:
    """True en cada pieza que no se aprueba."""
    return np.array([e.retira for e in est], bool)


def mahalanobis_desde(par: dict, X) -> np.ndarray:
    """Distancia de Mahalanobis² con parámetros guardados (sin scikit-learn)."""
    Z = (_limpio(np.atleast_2d(X)) - np.array(par["media"])) / np.array(par["escala"]) - np.array(par["centro"])
    return np.einsum("ij,jk,ik->i", Z, np.array(par["precision"]), Z)


class _SkUnaClase:
    una_clase = True

    def __init__(self, modelo):
        self.modelo = modelo

    def fit(self, Xb, X=None, y=None):
        self.p = make_pipeline(StandardScaler(), self.modelo).fit(_limpio(Xb))
        return self

    def puntaje(self, X):
        return -self.p.decision_function(_limpio(X))

    def predecir(self, X):
        return self.p.predict(_limpio(X)) == -1


class _SkSupervisado:
    una_clase = False

    def __init__(self, modelo):
        self.modelo = modelo

    def fit(self, Xb, X, y):
        self.p = make_pipeline(StandardScaler(), self.modelo).fit(_limpio(X), y)
        return self

    def puntaje(self, X):
        return self.p.predict_proba(_limpio(X))[:, 1]

    def predecir(self, X):
        return self.p.predict(_limpio(X)) == 1


def modelos():
    return {
        "tolerancias": Tolerancias(),
        "mahalanobis": Mahalanobis(),
        "mahalanobis_hotelling": Mahalanobis(umbral="hotelling"),
        "isolation_forest": _SkUnaClase(IsolationForest(n_estimators=200, random_state=0)),
        "ocsvm": _SkUnaClase(OneClassSVM(nu=0.05, gamma="scale")),
        "logistica": _SkSupervisado(LogisticRegression(class_weight="balanced", max_iter=2000)),
        "arbol": _SkSupervisado(DecisionTreeClassifier(max_depth=3, class_weight="balanced", random_state=0)),
        "svm_rbf": _SkSupervisado(SVC(class_weight="balanced", probability=True, random_state=0)),
        "random_forest": _SkSupervisado(
            RandomForestClassifier(200, class_weight="balanced", random_state=0)),
        "knn": _SkSupervisado(KNeighborsClassifier(3)),
    }


def ic_exacto(k: int, n: int, confianza: float = 0.95) -> tuple[float, float]:
    """IC exacto (Clopper-Pearson) de una tasa k/n; (nan, nan) si n = 0."""
    from scipy.stats import binomtest

    if not n:
        return float("nan"), float("nan")
    r = binomtest(int(k), int(n)).proportion_ci(confianza, method="exact")
    return float(r.low), float(r.high)


# Criterio del análisis por atributos atribuido al AIAG MSA 4.ª ed. (ADR 0017, guías secundarias)
AIAG = {"aceptable": (0.02, 0.05), "marginal": (0.05, 0.10)}  # (no detección máx., falsa alarma máx.)


def clase_aiag(no_detectadas: int, n_malas: int, falsas: int, n_buenas: int) -> str:
    """«aceptable», «marginal» o «inaceptable» según las tasas puntuales de no detección y de falsa alarma."""
    nd, fa = no_detectadas / n_malas, falsas / n_buenas
    for clase, (max_nd, max_fa) in AIAG.items():
        if nd <= max_nd + 1e-12 and fa <= max_fa + 1e-12:
            return clase
    return "inaceptable"
