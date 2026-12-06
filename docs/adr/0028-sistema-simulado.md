# ADR 0028 · El sistema simulado con los detectores de e13: eficacia del detector contra eficacia del sistema

**Estado:** aceptada · **Fecha:** 2026-12-06 · **Nivel:** N3 (validación en simulación; no hay banco ni datos propios, [#4](https://github.com/camilo-soto-villegas/inspeccion-golillas/issues/4)) · **Script:** `experimentos/e16_sistema.py` · **Módulo:** `golillas/linea.py` · **Issue:** [#24](https://github.com/camilo-soto-villegas/inspeccion-golillas/issues/24)

## Contexto
La precisión de un algoritmo no es la eficacia de la línea. Los resultados más favorables de la simulación de línea ([ADR 0012](0012-p7-linea.md)) son de la visión clásica de las primeras versiones; los de Dinomaly, PatchCore y los demás métodos de e13 ([ADR 0017](0017-n0-v2-estado-del-arte.md)) salen de otra evaluación. Aquí los dos se juntan: los puntajes de prueba de cada método de e13 y su latencia pasan por la línea simulada por eventos (#23), y se mide lo que realmente sale de la cinta.

Hay que distinguir dos límites que no son lo mismo:
- **Plazo** = distancia cámara-soplador / velocidad de la cinta (250 mm / v). La decisión de una pieza tiene que llegar antes de que ella llegue al soplador. Lo fija la latencia del método; poner más trabajadores no lo mejora.
- **Capacidad** = piezas por segundo que la visión procesa: N trabajadores en paralelo / latencia. Si la cinta trae más piezas que eso se arma una cola y las decisiones llegan cada vez más tarde, aunque la latencia sola cupiera en el plazo. Más trabajadores sí lo arreglan.

## Cómo se simuló
- **Piezas:** cada pieza de la línea es una de las piezas de prueba de MANTA (golillas roja y amarillo-verde, 222 y 216 piezas) con la decisión que e13 ya guardó (`retira` en `resultados/e13_metodos_puntajes.csv`); se recorren en orden al azar dentro de su clase. No se abre ninguna imagen.
- **Latencia:** la p95 si el CSV trae `ms_cpu_p95`; **el de la v7 no la trae, así que se usa la mediana (`ms_cpu`)**, medida en CPU de 4 hilos. Con la mediana el sistema sale algo mejor de lo que saldría con la p95. La corrida v8 (`--sufijo _v8`) usará la p95 si la trae. Ningún método se midió en GPU para esta tabla.
- **Línea:** el simulador por eventos con la estrategia elegida en e07 (**encoder**), 1.000 piezas por corrida, 20 % de malas (para tener ~200 por tasa), filas generadas como en e07, y la física con fuente (válvula, captura; [docs/valores.md](../valores.md) filas 53 a 55). El chorro, el encoder y el sensor valen lo del modelo viejo: sus supuestos se barren en el [ADR 0012](0012-p7-linea.md).
- **Barrido:** cinta a 25, 50, 100, 250, 500 y 1.000 mm/s; 1 y 4 trabajadores en paralelo. 7 métodos × 2 golillas × 6 velocidades × 2 = 168 corridas. AnomalyDINO no corrió en e13 y no está.
- **Pérdidas de una mala que pasa**, que suman exacto: no vista (el detector la dejó pasar) + plazo (la decisión llegó tarde) + soplo (el chorro no la sacó).

## Resultado
«Malas que pasan / buenas retiradas», en %, promedio de las dos golillas (cada golilla por separado está en `resultados/e16_sistema.csv`). El detector solo son las mismas piezas sin línea; cada celda del sistema sale de ~200 malas y ~800 buenas.

| Método | Latencia (ms) | Detector solo | 25 mm/s, 1 trab. | 25, 4 | 100, 1 | 100, 4 | 500, 1 | 500, 4 |
|---|---|---|---|---|---|---|---|---|
| clasica_4 | 13 | 58 / 3 | 58 / 3 | 59 / 3 | 58 / 3 | 57 / 3 | 59 / 3 | 58 / 3 |
| clasica_v3_6 | 13 | 56 / 3 | 57 / 3 | 57 / 3 | 57 / 3 | 56 / 3 | 58 / 3 | 57 / 3 |
| padim | 195 | 47 / 3 | 48 / 3 | 48 / 3 | 47 / 4 | 46 / 3 | **99 / 0** | 47 / 3 |
| patchcore_propio | 265 | 33 / 3 | 34 / 3 | 34 / 3 | 33 / 3 | 33 / 3 | **99 / 0** | 34 / 3 |
| patchcore | 3.140 | 28 / 4 | **35** / 4 | 28 / 4 | **100 / 0** | **100 / 0** | **100 / 0** | **100 / 0** |
| dinomaly | 4.240 | 15 / 3 | **100 / 0** | 15 / 3 | **100 / 0** | **100 / 0** | **100 / 0** | **100 / 0** |
| winclip | 11.133 | 31 / 4 | **100 / 0** | **100 / 0** | **100 / 0** | **100 / 0** | **100 / 0** | **100 / 0** |

![El sistema simulado contra el detector solo](../figuras/e16_sistema.png)

Lo que dice la tabla:
- **Los métodos rápidos (clásicas, 13 ms) son idénticos en el sistema y solos**, a cualquier velocidad hasta 1.000 mm/s: el sistema no les agrega pérdidas. Lo malo de la clásica es el detector (58 % de malas pasan), no la línea.
- **Los lentos pierden todo por plazo.** El plazo iguala la latencia a 250 / 3,14 s ≈ 80 mm/s para PatchCore, ≈ 59 mm/s para Dinomaly y ≈ 22 mm/s para WinCLIP: sobre eso, el 100 % de las malas pasan, **aunque el detector solo atrape el 72 %, el 85 % o el 69 %**. Con 4 trabajadores no mejora: el plazo no depende de cuántos haya. Dinomaly, el que mejor detecta solo (15 % de malas pasan), es el que más pierde: 100 % a 100 mm/s. WinCLIP no cabe ni a 25 mm/s (plazo 10 s, latencia 11 s).
- **PaDiM y el PatchCore propio caben en el plazo** (195 y 265 ms) (el plazo iguala la latencia en 940 mm/s el PatchCore propio y en 1.280 PaDiM), pero **con 1 trabajador a 500 mm/s se desbordan**: llegan 5,8 piezas por segundo y la visión procesa 3,8 a 5,3. Se arma una cola y del 40 al 72 % de las malas llegan tarde. Con 4 trabajadores desaparece (la capacidad pasa a 15 a 21 piezas por segundo). Eso es capacidad, no plazo.
- **A 25 mm/s con 1 trabajador** el plazo cabe (10 s), pero la capacidad no siempre: llegan 0,29 piezas por segundo y Dinomaly procesa 0,22 a 0,24, así que se arma una cola y pierde todo; PatchCore (0,32 a 0,38) apenas alcanza y pierde 7 puntos por la cola. Con 4 trabajadores Dinomaly vuelve a **15 % de malas que pasan, igual que solo**.
- **Las buenas retiradas** del sistema son las del detector (2 a 4 %), salvo cuando la decisión llega tarde: ahí **bajan a 0 %, y no es una buena noticia**, porque lo que se salva es solo que no se sopla nada. La tasa de buenas retiradas sola engaña.
- **Pérdida por soplo**: ~0,1 % de las malas con la física con fuente. Es una cota inferior: el chorro real no está medido (ver abajo). El [ADR 0012](0012-p7-linea.md) muestra que si saca el 95 % de lo centrado, se pierden 5 puntos más.
- **Buenas arrastradas por el chorro**: 0 en todas las corridas (la fila deja ≥ 46 mm entre centros).

**Qué se puede afirmar:** la eficacia del sistema simulado es la del detector **solo cuando la latencia y la capacidad caben**; la línea no mejora al detector, solo puede empeorarlo (por plazo, capacidad o soplo). Con un detector de varios segundos por pieza la cinta tendría que ir a 25 o 50 mm/s y con 4 trabajadores para que Dinomaly conserve su 15 %. **Qué no:** que esto valga para una planta real. Es validación en simulación, con latencias medidas en un servidor de CPU y piezas de un dataset público.

## Qué tendría que medir una planta en su banco
Todo lo que sigue es supuesto del simulador, con la fila de [docs/valores.md](../valores.md) que lo respalda o dice que no tiene fuente:

| Qué medir | Cómo | Por qué pesa | Fila |
|---|---|---|---|
| Latencia **p95 y p99** de cada método, en el hardware que se compre (CPU o GPU, con N procesos a la vez) | 300 piezas seguidas, con la cola de la visión armada | Fija el plazo y la capacidad: es lo que más cambia el resultado. Esta tabla usa la mediana en CPU | 8, 49, 50 |
| Retardo de apertura de la válvula y su dispersión, a la presión de trabajo | Osciloscopio entre la orden y el flujo | Corre el chorro `v · σ`: a 1.000 mm/s, 1 ms son 1 mm contra los ±7 mm de margen | 53, 54 |
| Jitter y retardo de la captura (disparo a imagen lista) | Con el modo de disparo por hardware de la cámara elegida | Se suma a la latencia | 55, 56 |
| **Eficacia del chorro según la distancia al centro**: probabilidad de sacar la golilla a 0, 3, 7, 10 y 15 mm, con la golilla real y la presión real | 100 pasadas por posición | Es el supuesto que más mueve las malas retiradas (95 % de eficacia: −5 puntos; borde de 2 mm: −10) | 57 |
| Pulsos de encoder perdidos | Contar pulsos contra una marca física en la cinta | Con 1 % de pérdida, el encoder solo se atrasa 2,5 mm; el segundo sensor lo corrige | 58 |
| Velocidad real de la cinta (oscilación y ruido) y **resbalamiento** de la golilla | Cámara rápida o marcas, 100 piezas | Decide si basta el encoder (hasta 4 %) o hace falta el segundo sensor ([ADR 0012](0012-p7-linea.md)) | ADR 0012 |
| Separación real entre golillas y fracción de encimadas | Fotos de la cinta cargada | La fila de aquí es generada (≥ 46 mm); si hay golillas a menos de 14 mm, el arrastre aparece (error corregido en el #23); las encimadas no están simuladas ([ADR 0018](0018-p0-alimentacion-encimadas.md)) | — |
| Probabilidad de que el sensor de confirmación acierte, y su posición | Pasar golillas sacadas y no sacadas | Decide cuántas fallas se avisan, no cuántas ocurren | 59 |
| Proporción real de malas | Muestreo de un lote | Con otra proporción cambian la cola y las tasas por pieza | — |

## Límites
- Las piezas de MANTA son una golilla por foto, de un dataset público y de 2 colores: la tasa de malas que el detector atrapa solo no es la de una planta (e13, ADR 0017).
- La latencia es de un servidor de 4 hilos de CPU, con una sola pieza a la vez; con N trabajadores se supone que la latencia de cada uno no sube (en un computador de 4 núcleos, no es cierto: la fila 60 queda sin medir).
- La decisión de cada método es la de e13 con su umbral conformal; no se fusionan detectores aquí.
- Una validación en banco queda para quien adopte la guía ([#4](https://github.com/camilo-soto-villegas/inspeccion-golillas/issues/4)).

Volver al [árbol](../arbol.md).
