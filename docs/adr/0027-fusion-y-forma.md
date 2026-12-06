# ADR 0027 · Fusión de detectores (Bonferroni conformal) y `forma`, un detector de silueta

**Estado:** aceptada como herramienta y método candidato; **sin evaluar todavía en MANTA** ([#14](https://github.com/camilo-soto-villegas/inspeccion-golillas/issues/14) queda abierto hasta esa corrida) · **Fecha:** 2026-12-06 · **Módulos:** `golillas/fusion.py`, `golillas/metodos/forma.py` · Usa el umbral conformal de `golillas/decision.py` ([ADR 0011](0011-p6-decision.md)), los estados de [#2](https://github.com/camilo-soto-villegas/inspeccion-golillas/issues/2) y la interfaz del [ADR 0017](0017-n0-v2-estado-del-arte.md)

## Contexto
Ningún detector cubre todos los defectos: la geométrica ve la forma y casi no ve la superficie, la superficial hace lo contrario ([ADR 0025](0025-clasica-superficial.md)). Un sistema híbrido junta varios y retira la pieza si **alguno** la rechaza (#14). Faltaba (1) una regla de fusión con una garantía de falso rechazo que se pueda escribir y probar, que trabaje con los puntajes que e14 y e15 ya guardan, sin reentrenar nada, y (2) un detector barato de la forma global de la silueta, que sirva también para una tableta sin agujero.

## Decisión 1 · Fusión Bonferroni conformal (`golillas/fusion.py`)
Entrada: por componente k = 1…K, un puntaje por pieza (para un método con varias vistas, el máximo de sus vistas: `puntaje_pieza`) en las buenas que calibran y en la prueba, alineados por pieza. ∞ y NaN son «no medida».

1. Cada componente tiene su umbral conformal a **α/K** con sus propios puntajes de calibración (`umbral_conformal`). Las no medidas no calibran, pero bajan α' con `alfa_con_no_medidas` (la misma corrección de e14 y e15).

> **Corrección del 6 dic 2026 (orquestador, antes de correr nada en MANTA).** La corrección de las no medidas se hace **una vez, por la unión**, no componente a componente: q = cota de la fracción de buenas que *algún* componente no mide, α' = `alfa_con_no_medidas(α, …)` y cada componente usa α'/K. Garantía: falso rechazo ≤ q + (1 − q)·α' ≤ α. Componente a componente se pagaba la cota de q K veces: con 289 buenas, α = 3 % y K = 3 no quedaba umbral (lo que el [ADR 0029](0029-e13-v8-remedicion.md) ya fijaba como α'/K). Las cifras de la simulación de abajo con corrección son de la versión anterior; la prueba `test_garantia_con_no_medidas_y_correccion` pasa con las dos.
2. La pieza se **retira si cualquier componente supera su umbral o no pudo medirla**. Nunca se aprueba una pieza que algún componente no midió (`NO_EVALUABLE`); si algún umbral no existe, `SIN_UMBRAL` y no se aprueba nada. Se devuelve el estado de cada pieza y, por pieza, qué componentes dispararon.
3. Latencia del híbrido: `latencia_serie` (suma, componentes uno tras otro) y `latencia_paralelo` (máximo, a la vez).

**Garantía.** Sea A_k «el componente k retira una buena nueva del mismo montaje y lote». El umbral conformal con α'_k deja P(A_k | medida) ≤ α'_k; las no medidas se retiran siempre, así que P(A_k) ≤ q_k + (1 − q_k)·α'_k, con q_k la cota de Clopper-Pearson de la fracción de no medidas. La corrección fija α'_k = (α/K − q_k)/(1 − q_k) y entonces P(A_k) ≤ α/K. Por la cota de la unión:

    P(falso rechazo del híbrido) = P(A_1 ∪ … ∪ A_K) ≤ Σ P(A_k) ≤ K · α/K = α

No supone nada de la dependencia entre componentes (independientes, correlacionados o iguales). El único supuesto es el de siempre en la conformal: las buenas de calibración no ajustaron los modelos y son intercambiables con las buenas que se juzgan.

**Qué cuesta.** La unión es conservadora: con independientes el falso rechazo real es 1 − (1 − α/K)^K (algo menor que α) y con componentes casi iguales queda cerca de α/K. Cada componente decide a un α/K más exigente, así que pierde sensibilidad por separado; el híbrido compensa si los componentes se complementan. Además, con K componentes hace falta n ≥ K/α − 1 buenas para que exista el umbral, y la corrección de las no medidas gasta parte del presupuesto α/K aunque no haya ninguna no medida (la cota de 0 de n): con n = 99 y α/K = 3,3 % esa cota (3 %) deja casi sin umbral; con las 1.000 que calibran en e14 y e15 cuesta 0,3 puntos.

**Prueba por simulación** (`tests/test_fusion.py`, puntajes gaussianos con cópula gaussiana, K = 3, α = 10 %, 1.500 repeticiones de «calibrar con 99 buenas nuevas y juzgar 40 nuevas»; tolerancia = 4 errores estándar de Monte Carlo):

| Caso | Falso rechazo medido (± error estándar) | Esperado |
|---|---|---|
| Independientes (correlación 0) | 0,0858 ± 0,0013 | 1 − 0,97³ = 0,0873 (el umbral con n = 99 da 3 % por componente, no 3,3 %) |
| Correlación 0,6 | 0,0691 ± 0,0012 | ≤ 0,10 |
| Correlación 0,95 (casi un detector) | 0,0442 ± 0,0010 | cerca de α/K = 0,033, lejos de α |
| 1 % de no medidas por componente, n = 1.000, con corrección | 0,0689 ± 0,0019 (total, contando las no medidas) | ≤ 0,10 |
| 8 % de no medidas por componente, n = 300, **sin** corrección | 0,2924 ± 0,0038 | pasa de 0,10: la corrección hace falta |

Las pruebas exigen la desigualdad (más el valor exacto en el caso independiente), no estas cifras, que dependen de la semilla.

**Demostración con el sintético** (no es MANTA): componentes = geométrica (`clasica_v3_6`), superficial y `forma`, ajustadas con 150 buenas (semilla 31), calibradas con 300 buenas distintas (semilla 34), α = 10 %, K = 3 (α/K = 3,3 %), prueba con 200 buenas (semilla 32) y 100 malas por familia (semilla 33). Falso rechazo del híbrido **4,5 %** (≤ 10 %; geométrica sola a α = 10 %: 6,5 %, superficial 8,0 %, forma 10,0 %). Fracción de malas retiradas:

| Familia | Híbrido | Geométrica sola | Superficial sola | Forma sola |
|---|---|---|---|---|
| raya_fina | 0,94 | 0,18 | **1,00** | 0,04 |
| mancha | 0,89 | 0,16 | **1,00** | 0,04 |
| perforacion | 0,99 | 0,25 | **1,00** | 0,08 |
| brillo_especular | **1,00** | 0,57 | **1,00** | 0,28 |
| rebaba_borde | 0,86 | 0,87 | 0,06 | 0,89 |
| agujero_descentrado | **1,00** | **1,00** | 0,04 | 0,07 |
| borde_interior | **1,00** | **1,00** | 0,56 | 0,06 |
| corte_radial, deformada, muesca, mordida | 1,00 | 1,00 | 0,98–1,00 | 0,26 · 1,00 · 0,99 · 1,00 |

Los componentes solos van a α = 10 % y el híbrido a 3,3 % por componente, así que la comparación favorece a los solos; aun así el híbrido cubre todas las familias, que ninguno cubre solo, y la pérdida es la de las familias donde decide un único componente (raya 1,00 → 0,94, mancha 1,00 → 0,89, rebaba 0,89 → 0,86). Eso es exactamente el costo de Bonferroni y es lo que MANTA tiene que confirmar o refutar.

## Decisión 2 · El método `forma` (`golillas/metodos/forma.py`)
Un detector de la silueta global de la pieza, genérico: no supone agujero ni radio, así que sirve para golillas y para la tableta de MANTA. Se registra en `METODOS` con familia «clasica».

| Paso | Qué hace | Parámetro (fijado a priori) |
|---|---|---|
| 1. Segmentar | Gris, gaussiana σ = 1, Otsu. El **fondo** es la clase que domina el marco de 3 px de la imagen (así la polaridad sale sola). La pieza es la componente más grande que no toca el borde, de ≥ 100 px²; si no hay, la vista no se mide (∞) | σ = 1 px; marco 3 px; área mínima 100 px² |
| 2. Silueta | Contorno exterior relleno (el agujero no cuenta) | — |
| 3. Descriptores (15) | log del área, log del perímetro, circularidad 4πA/P², solidez (A / casco convexo), extensión (A / rectángulo mínimo girado), log de los ejes mayor y menor y excentricidad de la elipse equivalente (de los momentos centrales), y los 7 momentos de Hu en −sign(h)·log10\|h\| | piso de Hu 1e-15 |
| 4. Modelo | **Uno por posición de vista** (cada una de las 5 vistas de MANTA tiene otro ángulo de cámara): escalado robusto (mediana y rango intercuartil, con piso 1e-3) y covarianza de Ledoit-Wolf. Puntaje = distancia de Mahalanobis (la raíz) | piso del IQR 1e-3; mínimo 10 buenas medidas por vista |
| 5. Pieza | `puntajes_vistas` devuelve una columna por vista; la pieza toma el máximo (lo hace quien llama, como los demás) | — |

Una vista que no se puede medir, o cuyo modelo no se pudo ajustar (menos de 10 buenas medidas), puntúa ∞; si ninguna vista se puede ajustar, `ajustar` falla. Solo se aprende de buenas.

**Cómo se fijaron los parámetros.** A priori, mirando el generador y el diseño (el σ quita el grano JPEG; el marco de 3 px es más grueso que el ruido de borde; el área mínima de 100 px² es ≈ 1 % de la pieza; los pisos evitan dividir por un descriptor casi constante). Los dos pisos (IQR de 1e-6 a 1e-3 y Hu de 1e-30 a 1e-15) se ajustaron una vez, antes de la tabla final, porque con siluetas perfectamente simétricas de las pruebas unitarias el IQR ≈ 0 disparaba la distancia a 3·10⁸ y un Hu exactamente 0 saltaba a ±30; la primera pasada del AUC, hecha antes, dio lo mismo a un par de milésimas. No se cambió ningún parámetro mirando el AUC por familia; no se hizo ablación de los descriptores (queda por hacer si MANTA lo pide). Nada se ajustó con MANTA ni con pruebas selladas.

## Resultados sintéticos de `forma` (no son MANTA)
Mismo protocolo del [ADR 0025](0025-clasica-superficial.md): vistas de 256 × 256 recortadas alrededor de la golilla, ajuste con 150 buenas (semilla 31), prueba con 200 buenas (semilla 32) y 100 malas por familia (semilla 33), severidad 1. AUC con IC95 por bootstrap (500 remuestras); entre paréntesis, malas sin medir (∞). Las columnas de la geométrica y la superficial reproducen las del ADR 0025.

| Familia | Geométrica | Superficial | **Forma** |
|---|---|---|---|
| deformada | 0,997 (69) | 0,997 (63) | **1,000** [1,00–1,00] (0) |
| muesca_exterior | 0,995 | 0,994 | **0,998** [1,00–1,00] |
| mordida_exterior | 0,995 (1) | 0,992 (1) | **0,998** [0,99–1,00] |
| rebaba_borde | 0,965 [0,94–0,98] | 0,537 | 0,954 [0,92–0,98] |
| corte_radial | 0,995 (18) | 0,994 (18) | 0,567 [0,48–0,64] |
| borde_interior | 0,995 | 0,768 | 0,508 [0,44–0,58] |
| agujero_descentrado | 0,995 | 0,483 | 0,502 [0,44–0,57] |
| perforacion | 0,788 | 0,994 | 0,536 [0,47–0,60] |
| raya_fina | 0,598 | 0,993 | 0,498 [0,43–0,57] |
| mancha | 0,607 | 0,992 | 0,524 [0,46–0,59] |
| brillo_especular | 0,863 | 0,995 | 0,630 [0,56–0,70] |

Con severidad 0,5 `forma` queda igual en las familias de forma, baja en la rebaba a 0,907 (geométrica 0,839, superficial 0,537) y sigue en 0,51–0,55 en rayas, manchas, perforación y brillo. **Sin medir:** 0 de 150 que ajustan, 0 de 200 buenas de prueba y 0 de 1.100 malas; la geométrica y la superficial dejan sin medir hasta 69 de 100 en `deformada`.

**Velocidad:** mediana de 100 vistas de 256 × 256, un hilo, CPU del MacBook: **0,6–0,7 ms por vista** (p95 0,85 ms); el objetivo era < 20 ms. La prueba `test_menos_de_20_ms_por_vista` (marcada `lento`) lo vigila. Las 5 vistas costarían ≈ 3 ms.

Lectura:
- **Lo que ve `forma`:** la silueta rota por fuera (deformada, muesca, mordida, rebaba), con AUC ≥ 0,95 y **sin ninguna pieza sin medir**, algo que a la geométrica y a la superficial les falla en las deformadas. Cuesta unas 14 veces menos que la geométrica (9,2 ms en el ADR 0025).
- **Lo que no ve:** todo lo que pasa dentro de la silueta (agujero descentrado, borde interior, perforación, rayas, manchas): AUC ≈ 0,5, que es lo esperado de un detector que ignora el interior. No reemplaza a nadie; es una pieza barata para el híbrido, que ya cubre la forma exterior con un único descriptor genérico.
- **En las familias de forma exterior no supera a la geométrica** (empata); su ventaja es medir siempre y servir sin agujero. Si MANTA mide mejor o peor que la geométrica en la tableta, es lo que #14 tiene que decir.
- El sintético tiene una sola silueta «normal» casi circular. En MANTA las 5 vistas ven la pieza en perspectiva (la silueta cambia con el ángulo) y hay sombras y reflejos que Otsu puede pegar a la pieza: ahí es donde `forma` puede fallar y lo que el modelo por vista debe absorber.

## Lo que falta (lo hace el orquestador, una sola vez)
- **Evaluar en MANTA** con el protocolo de e13/e14, una sola vez, por defecto y sin ajustar nada: `forma` sola y el híbrido (geométrica + superficial + `forma`, y con una red) con `fusion.calibrar` sobre los puntajes guardados de las que calibran (e14 y e15 los guardan) contra cada componente por separado, por familia de defecto, con 1 y 5 vistas (#8).
- Medir la latencia real de cada componente en el servidor y aplicar `latencia_serie` y `latencia_paralelo`.
- Decidir α para el híbrido: con K componentes a α/K hace falta calibrar con n ≥ K/α − 1 buenas.
- No está probado que los puntajes de MANTA sean intercambiables entre calibración y prueba (lote y montaje); es el supuesto de la conformal, no de esta regla.
- Ablación de descriptores de `forma` y una segmentación robusta a sombras si MANTA la necesita.

Volver al [árbol](../arbol.md).
