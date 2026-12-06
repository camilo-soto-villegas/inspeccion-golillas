"""Proceso 7 · Línea de producción simulada: de la decisión a la golilla fuera de la cinta.

Vista desde arriba: la cinta avanza en +x. En x = 0 hay un sensor fotoeléctrico que
dispara la cámara. Aguas abajo, en x = L, una boquilla de aire sopla la golilla
mala fuera de la cinta. El problema es de tiempo: hay que saber CUÁNDO la golilla
mala pasa frente a la boquilla, aunque la cinta cambie de velocidad y las piezas
resbalen un poco.

Estrategias de seguimiento (las opciones N3 de este proceso):
- "temporizador": dispara a t_foto + L / v_nominal. Supone velocidad constante.
- "encoder": cuenta el avance real de la cinta con un encoder; dispara cuando la
  cinta avanzó L. Corrige los cambios de velocidad, no el resbalamiento.
- "encoder+sensor": como el anterior, pero un segundo sensor 40 mm antes de la
  boquilla vuelve a ubicar la pieza. Corrige también el resbalamiento.

Dos motores (#23, ADR 0012 sección del 6 dic 2026):
- "eventos" (el de siempre): simulación por eventos discretos. Una cola de prioridad ordena en el tiempo la
  foto, la decisión, la apertura de la válvula, el soplo y la confirmación; cada soplo ve la posición de
  TODAS las piezas en ese instante, incluidas las que aún no pasan por la cámara.
- "secuencial": el simulador anterior, conservado para reproducir la tabla vieja del ADR 0012. Procesa las
  piezas una por una, y al calcular el soplo de una solo ve las anteriores (las siguientes tienen t_foto = nan).
  Tiene el error lógico del #23: no arrastra a una buena que va detrás de una mala.

Los parámetros por defecto son los fijos del modelo viejo (`Parametros()` es determinista). `Parametros.con_fisica()`
agrega variabilidad de válvula, captura, soplo, encoder y sensor; sus valores y fuentes están en docs/valores.md.

Unidades: mm, s. Todo es reproducible con la semilla.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field, replace

import numpy as np

ESTRATEGIAS = ("temporizador", "encoder", "encoder+sensor")
MOTORES = ("eventos", "secuencial")


# Valores de partida de la física (#23). Solo entran los que tienen fuente (docs/valores.md, filas 53 y 54). Los que
# son «supuesto, por medir en el banco» quedan neutros (el valor del modelo viejo) y se barren aparte (e07, e16).
FISICA = dict(sigma_valvula=0.001, jitter_captura=0.0027)
SUPUESTOS = dict(  # rangos de barrido de lo que no tiene fuente: (nombre, valores); el primero es el neutro
    p_soplo_max=(1.0, 0.99, 0.95, 0.90), borde_soplo=(0.0, 1.0, 2.0, 4.0),
    perdida_pulsos=(0.0, 1e-4, 1e-3, 1e-2), p_sensor_confirma=(1.0, 0.99, 0.95, 0.90))


@dataclass
class Parametros:
    v0: float = 500.0  # velocidad nominal de la cinta (mm/s)
    L: float = 250.0  # distancia cámara → boquilla (mm)
    d_sensor2: float = 40.0  # segundo sensor, mm antes de la boquilla
    hueco_min: float = 30.0  # separación mínima entre piezas (mm, borde a borde aprox.)
    hueco_medio: float = 40.0  # separación extra media (exponencial, mm)
    p_mala: float = 0.10
    oscilacion: float = 0.08  # ±8 % de velocidad, periodo 3 s
    ruido_v: float = 0.02  # ruido lento de velocidad (fracción)
    resbale: tuple = (0.0, 0.04)  # tras la cámara cada pieza avanza (1 − ε)·cinta, ε uniforme
    t_captura: float = 0.005  # cámara + transferencia (s)
    t_valvula: float = 0.010  # retardo de apertura de la válvula (s)
    t_soplo: float = 0.015  # duración del soplo (s)
    medio_ancho_soplo: float = 7.0  # el chorro retira piezas con centro a ±7 mm
    resolucion_encoder: float = 0.1  # mm por pulso
    dt: float = 0.0005  # paso de integración (s)
    # --- física del soplador y los sensores (#23). Los valores por defecto la apagan (modelo viejo) ---
    sigma_valvula: float = 0.0  # desviación estándar del retardo de apertura de la válvula (s)
    jitter_captura: float = 0.0  # ancho (pico a pico, uniforme) de la variación de t_captura (s)
    p_soplo_max: float = 1.0  # probabilidad de expulsar una pieza centrada en el chorro
    borde_soplo: float = 0.0  # mm: ancho del borde del chorro (logística); 0 = escalón en ±medio_ancho_soplo
    perdida_pulsos: float = 0.0  # fracción de los pulsos del encoder que no se cuentan
    p_sensor_confirma: float = 1.0  # probabilidad de que el sensor de confirmación avise de una expulsión fallida
    d_confirmacion: float = 60.0  # el sensor de confirmación está a esta distancia (mm) aguas abajo de la boquilla
    trabajadores: int = 1  # piezas que la visión procesa en paralelo (N trabajadores)

    @classmethod
    def con_fisica(cls, **kw) -> Parametros:
        """El modelo con variabilidad: los valores de partida y su fuente (o «supuesto») están en docs/valores.md."""
        return cls(**{**FISICA, **kw})

    def con_variabilidad(self, **kw) -> Parametros:
        """Este mismo caso (cinta, distancias, piezas) con la física de `FISICA`."""
        return replace(self, **{**FISICA, **kw})

    def determinista(self) -> Parametros:
        """El mismo caso con la física apagada: los fijos del modelo viejo."""
        return replace(self, sigma_valvula=0.0, jitter_captura=0.0, p_soplo_max=1.0, borde_soplo=0.0,
                       perdida_pulsos=0.0, p_sensor_confirma=1.0)


@dataclass
class Pieza:
    x0: float  # posición inicial (mm, negativa: aún no llega a la cámara)
    mala: bool
    resbale: float
    imagen: int = -1  # índice de la variante de imagen que ve la cámara
    t_foto: float = np.nan
    t_decision: float = np.nan
    dice_mala: bool = False
    t_disparo: float = np.nan
    a_tiempo: bool = True
    retirada: bool = False
    t_retiro: float = np.nan
    t_apertura: float = np.nan  # instante real en que la válvula abrió
    fallo_avisado: bool = False  # el sensor de confirmación avisó que la expulsión falló


@dataclass
class Simulacion:
    par: Parametros
    estrategia: str
    t: np.ndarray
    S: np.ndarray  # avance acumulado de la cinta (mm)
    piezas: list[Pieza]
    soplos: list[tuple[float, float]] = field(default_factory=list)

    def x(self, p: Pieza, t):
        return posicion(p, np.interp(t, self.t, self.S))

    def resumen(self) -> dict:
        malas = [p for p in self.piezas if p.mala and np.isfinite(p.t_foto)]
        buenas = [p for p in self.piezas if not p.mala and np.isfinite(p.t_foto)]
        dur = self.t[-1]
        return dict(
            estrategia=self.estrategia, v0=self.par.v0,
            piezas_min=60 * len(malas + buenas) / dur,
            malas=len(malas), buenas=len(buenas),
            malas_retiradas=np.mean([p.retirada for p in malas]) if malas else np.nan,
            buenas_retiradas=np.mean([p.retirada for p in buenas]) if buenas else np.nan,
            malas_no_vistas=np.mean([not p.dice_mala for p in malas]) if malas else np.nan,
            malas_tarde=np.mean([p.dice_mala and not p.a_tiempo for p in malas]) if malas else np.nan,
            malas_soplo_errado=np.mean([p.dice_mala and p.a_tiempo and not p.retirada for p in malas])
            if malas else np.nan,
            buenas_falsa_alarma=np.mean([p.dice_mala for p in buenas]) if buenas else np.nan,
            buenas_arrastradas=np.mean([p.retirada and not p.dice_mala for p in buenas]) if buenas else np.nan,
            malas_pasan=np.mean([not p.retirada for p in malas]) if malas else np.nan,
            malas_pasan_avisadas=np.mean([not p.retirada and p.fallo_avisado for p in malas]) if malas else np.nan,
        )


def posicion(p: Pieza, S):
    """Antes de la cámara la pieza va pegada a la cinta; después resbala un poco
    (vibración): avanza (1 − ε) de lo que avanza la cinta."""
    d = p.x0 + S
    return np.minimum(d, (1 - p.resbale) * d)


def _escenario(par: Parametros, duracion: float, semilla: int, piezas_dadas=None):
    """La cinta (velocidad real y avance acumulado) y la fila de piezas; la misma para los dos motores."""
    rng = np.random.default_rng(semilla)
    t = np.arange(0, duracion + 2, par.dt)
    # velocidad real de la cinta: oscilación + ruido lento (paseo suavizado)
    # ruido blanco filtrado con una media móvil de 1 s (vía suma acumulada: rápido)
    w = max(int(1.0 / par.dt), 1)
    c = np.cumsum(np.concatenate([np.zeros(w), rng.normal(0, 1, t.size + w)]))
    ruido = (c[w:][: t.size] - c[: t.size]) / w
    ruido = par.ruido_v * ruido / max(np.std(ruido), 1e-9)
    v = par.v0 * (1 + par.oscilacion * np.sin(2 * np.pi * t / 3.0 + rng.uniform(0, 6.28)) + ruido)
    S = np.concatenate([[0], np.cumsum(v[:-1] * par.dt)])
    # piezas en fila
    piezas, x = [], -60.0
    while x > -(par.v0 * duracion):
        mala = rng.random() < par.p_mala
        piezas.append(Pieza(x, mala, rng.uniform(*par.resbale)))
        x -= 16 + par.hueco_min + rng.exponential(par.hueco_medio)
    if piezas_dadas is not None:  # fila a medida (pruebas): se reemplaza la sorteada, sin tocar la semilla
        piezas = piezas_dadas
    return rng, t, S, piezas


def _simular_secuencial(par: Parametros, estrategia: str, vision, duracion: float = 60.0, semilla: int = 0,
                        piezas=None) -> Simulacion:
    """El motor anterior (ver el docstring del módulo): se conserva tal cual para la tabla vieja del ADR 0012."""
    rng, t, S, piezas = _escenario(par, duracion, semilla, piezas)
    sim = Simulacion(par, estrategia, t, S, piezas)

    def cruce(p, xpos):
        """Primer instante en que la pieza llega a xpos (interpolado)."""
        xs = posicion(p, S)
        k = np.searchsorted(xs, xpos)
        if k == 0 or k >= len(t):
            return np.nan
        return t[k - 1] + (xpos - xs[k - 1]) / (xs[k] - xs[k - 1]) * par.dt

    def encoder(t_):  # lectura cuantizada del avance de la cinta
        return np.floor(np.interp(t_, t, S) / par.resolucion_encoder) * par.resolucion_encoder

    libre = 0.0  # la visión procesa una pieza a la vez (cola)
    for p in piezas:
        p.t_foto = cruce(p, 0.0)
        if not np.isfinite(p.t_foto) or p.t_foto > duracion:
            p.t_foto = np.nan
            continue
        p.dice_mala, ms = vision(p, rng)
        inicio = max(p.t_foto + par.t_captura, libre)
        p.t_decision = inicio + ms / 1000
        libre = p.t_decision
        if not p.dice_mala:
            continue
        lag = 1 - np.mean(par.resbale)  # resbalamiento medio, calibrado: todas lo compensan
        if estrategia == "temporizador":
            llegada = p.t_foto + par.L / (par.v0 * lag)
        elif estrategia == "encoder":
            meta = encoder(p.t_foto) + par.L / lag
            k = np.searchsorted(S, meta)
            llegada = t[min(k, len(t) - 1)]
        elif estrategia == "encoder+sensor":
            t_s2 = cruce(p, par.L - par.d_sensor2)
            meta = encoder(t_s2) + par.d_sensor2 / lag
            k = np.searchsorted(S, meta)
            llegada = t[min(k, len(t) - 1)]
        else:
            raise ValueError(estrategia)
        # se ordena el soplo para que el chorro quede centrado en la llegada estimada
        p.t_disparo = llegada - par.t_valvula - par.t_soplo / 2
        if p.t_decision > p.t_disparo:
            p.a_tiempo = False
            continue
        t_medio = p.t_disparo + par.t_valvula + par.t_soplo / 2
        sim.soplos.append((p.t_disparo + par.t_valvula, p.t_disparo + par.t_valvula + par.t_soplo))
        for q in piezas:
            if not q.retirada and np.isfinite(q.t_foto) and abs(sim.x(q, t_medio) - par.L) <= par.medio_ancho_soplo:
                q.retirada = True
                q.t_retiro = t_medio
    return sim


def posicion_v(x0, resbale, S):
    """`posicion` para arreglos de piezas (x0 y resbale) en un mismo avance S de la cinta."""
    d = x0 + S
    return np.minimum(d, (1 - resbale) * d)


def prob_expulsion(par: Parametros, dist):
    """Probabilidad de que el chorro saque una pieza cuyo centro está a `dist` mm del centro del chorro.

    Con `borde_soplo = 0` es el escalón del modelo viejo (1 dentro de ±medio_ancho_soplo, 0 fuera). Con borde
    es una logística: 50 % de `p_soplo_max` justo en medio_ancho_soplo (supuesto, ver docs/valores.md)."""
    dist = np.asarray(dist, float)
    if par.borde_soplo <= 0:
        return np.where(dist <= par.medio_ancho_soplo, par.p_soplo_max, 0.0)
    z = np.clip((dist - par.medio_ancho_soplo) / par.borde_soplo, -50, 50)
    return par.p_soplo_max / (1 + np.exp(z))


# prioridad de los eventos que coinciden en el tiempo: primero lo que ya pasó en la cinta
_FOTO, _DECISION, _APERTURA, _SOPLO, _CONFIRMA = range(5)


def simular(par: Parametros, estrategia: str, vision, duracion: float = 60.0, semilla: int = 0,
            motor: str = "eventos", piezas=None) -> Simulacion:
    """`vision(pieza, rng) -> (dice_mala, ms_procesamiento)` decide cada pieza.

    Motor "eventos" (por defecto): cola de prioridad por tiempo con la foto, la decisión, la apertura de la
    válvula, el soplo y la confirmación. En cada soplo se evalúan las posiciones de todas las piezas en ese
    instante, y cada una sale con la probabilidad `prob_expulsion` según su distancia al centro del chorro.
    Con la física apagada (`par.determinista()`) solo difiere del motor "secuencial" por el arrastre de las
    piezas que van detrás de una mala. `piezas` (opcional) reemplaza la fila sorteada: lista de `Pieza`."""
    if estrategia not in ESTRATEGIAS:
        raise ValueError(estrategia)
    if motor == "secuencial":
        return _simular_secuencial(par, estrategia, vision, duracion, semilla, piezas)
    if motor != "eventos":
        raise ValueError(motor)
    rng, t, S, piezas = _escenario(par, duracion, semilla, piezas)
    rf = np.random.default_rng([semilla, 7])  # la física tiene su propia semilla: el escenario y la visión no cambian
    sim = Simulacion(par, estrategia, t, S, piezas)
    n = len(piezas)
    x0 = np.array([p.x0 for p in piezas])
    resb = np.array([p.resbale for p in piezas])
    fuera = np.zeros(n, bool)  # ya expulsadas
    lag = 1 - np.mean(par.resbale)  # resbalamiento medio, calibrado: todas lo compensan

    def t_cruce(i, xpos):
        """Instante en que la pieza i llega a xpos (la posición es monótona en el avance S de la cinta)."""
        s_nec = xpos / (1 - resb[i]) - x0[i] if xpos > 0 else xpos - x0[i]
        if s_nec < 0 or s_nec > S[-1]:
            return np.nan
        return float(np.interp(s_nec, S, t))

    def encoder(t_):  # lectura cuantizada del avance de la cinta
        return np.floor(np.interp(t_, t, S) / par.resolucion_encoder) * par.resolucion_encoder

    def perdidos(mm):  # pulsos que el encoder no cuenta mientras la cinta avanza `mm`
        k = int(round(mm / par.resolucion_encoder))
        return rf.binomial(k, par.perdida_pulsos) * par.resolucion_encoder if par.perdida_pulsos > 0 else 0.0

    cola: list = []
    seq = 0

    def agendar(tiempo, tipo, i):
        nonlocal seq
        seq += 1
        heapq.heappush(cola, (tiempo, tipo, seq, i))

    for i in range(n):
        tf = t_cruce(i, 0.0)
        if np.isfinite(tf) and tf <= duracion:
            agendar(tf, _FOTO, i)
    libres = [0.0] * max(par.trabajadores, 1)  # cuándo queda libre cada trabajador de la visión
    heapq.heapify(libres)

    while cola:
        ahora, tipo, _, i = heapq.heappop(cola)
        p = piezas[i]
        if tipo == _FOTO:
            p.t_foto = ahora
            p.dice_mala, ms = vision(p, rng)
            cap = max(par.t_captura + rf.uniform(-par.jitter_captura / 2, par.jitter_captura / 2), 0.0)
            inicio = max(ahora + cap, heapq.heappop(libres))
            p.t_decision = inicio + ms / 1000
            heapq.heappush(libres, p.t_decision)
            agendar(p.t_decision, _DECISION, i)
        elif tipo == _DECISION:
            if not p.dice_mala:
                continue
            if estrategia == "temporizador":
                llegada = p.t_foto + par.L / (par.v0 * lag)
            elif estrategia == "encoder":
                meta = encoder(p.t_foto) + par.L / lag + perdidos(par.L / lag)
                llegada = t[min(np.searchsorted(S, meta), len(t) - 1)]
            else:  # encoder+sensor
                t_s2 = t_cruce(i, par.L - par.d_sensor2)
                meta = encoder(t_s2) + par.d_sensor2 / lag + perdidos(par.d_sensor2 / lag)
                llegada = t[min(np.searchsorted(S, meta), len(t) - 1)]
            # se ordena el soplo para que el chorro quede centrado en la llegada estimada (con la válvula nominal)
            p.t_disparo = llegada - par.t_valvula - par.t_soplo / 2
            if p.t_decision > p.t_disparo:
                p.a_tiempo = False  # plazo: la decisión llega después de la pieza
                continue
            agendar(p.t_disparo, _APERTURA, i)
        elif tipo == _APERTURA:
            p.t_apertura = ahora + max(par.t_valvula + rf.normal(0, par.sigma_valvula), 0.0)
            sim.soplos.append((p.t_apertura, p.t_apertura + par.t_soplo))
            agendar(p.t_apertura + par.t_soplo / 2, _SOPLO, i)
        elif tipo == _SOPLO:
            xs = posicion_v(x0, resb, np.interp(ahora, t, S))
            dist = np.abs(xs - par.L)
            cand = np.flatnonzero(~fuera & (dist <= par.medio_ancho_soplo + 12 * par.borde_soplo))
            if cand.size:
                prob = prob_expulsion(par, dist[cand])
                salen = cand[rf.random(cand.size) < prob]
                fuera[salen] = True
                for j in salen:
                    piezas[j].retirada = True
                    piezas[j].t_retiro = ahora
            if par.d_confirmacion > 0 and not p.retirada:  # el sensor mira si la pieza ordenada sigue en la cinta
                tc = t_cruce(i, par.L + par.d_confirmacion)
                if np.isfinite(tc):
                    agendar(max(tc, ahora), _CONFIRMA, i)
        else:  # _CONFIRMA
            if not p.retirada:
                p.fallo_avisado = bool(rf.random() < par.p_sensor_confirma)
    return sim
