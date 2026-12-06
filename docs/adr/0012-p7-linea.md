# ADR 0012 · P7 Línea: encoder en la cinta

**Estado:** aceptada · **Fecha:** 2026-11-27 · **Nivel:** N3 · **Script:** `experimentos/e07_linea.py` · **Módulo:** `golillas/linea.py`

## Contexto
Detectar la golilla mala no basta: hay que soplarla justo cuando pasa frente a la boquilla, 250 mm después de la cámara. La cinta no va a velocidad constante (oscila ±8 % y tiene ruido) y las piezas resbalan un poco. El chorro de aire solo saca piezas a ±7 mm de la boquilla.

![La línea simulada](../figuras/e07_linea.gif)

## Opciones (3)
1. **Temporizador**: soplar a `t_foto + distancia / velocidad nominal`. Supone velocidad constante.
2. **Encoder**: un sensor en el rodillo cuenta el avance real de la cinta (0,1 mm por pulso). Se sopla cuando la cinta avanzó 250 mm desde la foto.
3. **Encoder + segundo sensor**: además, un sensor 40 mm antes de la boquilla vuelve a ubicar la pieza.

## Cómo se simuló
Piezas en fila con separaciones al azar y 10 % de malas. Cada pieza se ve con una variante girada de una foto real, juzgada por un inspector calibrado sin esa foto (detecta el 100 % de las malas y no marca ninguna buena; tarda 43 ms de mediana). Se modela la cola de la visión, la captura (5 ms), la válvula (10 ms) y el soplo (15 ms). Duración: 60 s por caso.

## Criterio
La estrategia más simple que retire ≥ 99 % de las malas marcadas y arrastre ≤ 1 % de buenas en todas las velocidades que la visión alcanza, con resbalamiento de 0 a 4 %.

## Resultado
| Velocidad (mm/s) | Piezas/min | Temporizador | Encoder | Encoder + sensor |
|---|---|---|---|---|
| 100 | 70 | 86 % | **100 %** | 100 % |
| 500 | 349 | 30 % | **100 %** | 100 % |
| 1.000 | 704 | 20 % | **100 %** | 100 % |
| 1.500 | 999 | 19 % | **100 %** | 100 % |
| 2.000 | 1.311 | 9 % | 29 % | 29 % |

(% de malas marcadas que salen de la cinta; ninguna estrategia arrastró buenas.)

![Retiro según velocidad](../figuras/e07_linea_velocidad.png)

A 2.000 mm/s el problema ya no es el seguimiento: la visión no alcanza a decidir antes de que la pieza llegue a la boquilla (71 % llegan tarde).

| Resbalamiento (a 500 mm/s) | Temporizador | Encoder | Encoder + sensor |
|---|---|---|---|
| 0–2 % | 30 % | 100 % | 100 % |
| 0–4 % | 27 % | 100 % | 100 % |
| 0–8 % | 23 % | 65 % | **100 %** |
| 0–12 % | 23 % | 43 % | **100 %** |

![Retiro según resbalamiento](../figuras/e07_linea_resbale.png)

## Decisión
**Encoder**, hasta 1.500 mm/s (≈ 1.000 piezas por minuto). Si en la cinta real las piezas resbalan más de 4 %, se agrega el segundo sensor. El temporizador no sirve: con ±8 % de oscilación de velocidad, el error de posición supera los ±7 mm del chorro.

## Límites
Es una simulación: la oscilación, el resbalamiento y los retardos son supuestos razonables, no mediciones de una cinta real.

## Actualización del 2026-12-06: simulación por eventos discretos ([#23](https://github.com/camilo-soto-villegas/inspeccion-golillas/issues/23))
La auditoría encontró dos fallas en el simulador de arriba. Lo de arriba se conserva como se escribió; esta sección dice qué cambió y qué cambia en las cifras.

**1. Error lógico.** El simulador procesaba las piezas una por una. Al calcular el soplo de una mala solo veía a las piezas ya fotografiadas (las siguientes tenían `t_foto = nan`), así que una buena pegada detrás nunca salía arrastrada. Ahora `golillas/linea.py` es una **simulación por eventos discretos**: una cola de prioridad ordena foto, decisión, apertura de la válvula, soplo y confirmación, y cada soplo evalúa la posición de todas las piezas en ese instante. El motor viejo queda como `motor="secuencial"` para reproducir la tabla anterior.

**Prueba de regresión** (`tests/test_linea.py`): una mala y, 5 mm detrás, una buena. Con el motor nuevo la buena sale arrastrada; con el viejo no (`test_el_motor_secuencial_viejo_no_arrastra_a_la_buena` fija esa conducta: la prueba nueva falla contra el simulador anterior, comprobado). Con las piezas separadas los dos motores dan resultados idénticos.

**2. Física.** Los valores fijos pasan a distribuciones. Cada parámetro lleva su fuente, o dice «supuesto», en [docs/valores.md](../valores.md) (filas 53 a 60). Solo entran a la corrida base los que tienen fuente: variabilidad de la válvula (σ = 1 ms) y de la captura (2,7 ms pico a pico). La eficacia del soplo según la distancia al centro del chorro, la pérdida de pulsos del encoder y el sensor de confirmación **no tienen fuente**: en la corrida base valen lo del modelo viejo (escalón en ±7 mm, sin pérdidas, sensor perfecto) y se barren aparte.

**3. Inspector.** e07 juzga cada variante con el umbral conformal que dejó el [#28](0011-p6-decision.md) (Mahalanobis² y umbral dejando una buena fuera, α = 1/15 con 14 buenas) en vez de Hotelling. Cambia la visión: las malas siguen en 100 %, pero las **buenas retiradas pasan de 0 % a 6,7 %** (era de esperar con α = 1/15). Los tiempos de cómputo son los medidos antes en norea-node (mediana 42,8 ms): no se volvieron a medir.

### Tabla vieja contra nueva
% de malas marcadas que salen de la cinta, **viejo → nuevo** (nuevo = eventos con la física con fuente; la visión es la misma en ambos):

| Velocidad (mm/s) | Piezas/min | Temporizador | Encoder | Encoder + sensor |
|---|---|---|---|---|
| 100 | 70 | 85 % → 85 % | 100 % → 100 % | 100 % → 100 % |
| 500 | 349 | 30 % → 31 % | 100 % → 100 % | 100 % → 100 % |
| 1.000 | 704 | 20 % → 19 % | 100 % → 100 % | 100 % → 100 % |
| 1.500 | 999 | 19 % → 17 % | 100 % → 100 % | 100 % → 100 % |
| 2.000 | 1.311 | 9 % → 9 % | 29 % → 29 % | 29 % → 29 % |

| Resbalamiento (a 500 mm/s) | Temporizador | Encoder | Encoder + sensor |
|---|---|---|---|
| 0–2 % | 30 % → 28 % | 100 % → 100 % | 100 % → 100 % |
| 0–4 % | 27 % → 25 % | 100 % → 100 % | 100 % → 100 % |
| 0–8 % | 23 % → 23 % | 65 % → 63 % | 100 % → 100 % |
| 0–12 % | 23 % → 24 % | 43 % → 41 % | 100 % → 100 % |

**La decisión no cambia: encoder, hasta 1.500 mm/s.** Las diferencias del temporizador son ruido de la variabilidad de la válvula y de la captura. Buenas arrastradas: 0 % en todos los casos, antes y ahora.

**Por qué el arrastre no se nota en e07.** La fila generada deja al menos 46 mm entre centros de piezas y el chorro llega a ±7 mm: ninguna vecina está al alcance, así que el error lógico no afectaba a e07. Aparece cuando el chorro es más ancho (`resultados/e07_arrastre.csv`, encoder, 500 mm/s): buenas arrastradas con medio ancho de 50 mm, 2,0 % (viejo) contra 3,6 % (nuevo); con 80 mm, 8,4 % contra 17,3 %. El simulador viejo subestimaba el arrastre a la mitad.

### Cuánto pesan los supuestos sin fuente
% de malas retiradas a 500 mm/s, de a un supuesto por vez (`resultados/e07_sensibilidad.csv`):

| Supuesto | Valor | Encoder | Encoder + sensor |
|---|---|---|---|
| Eficacia máxima del chorro | 1,00 / 0,99 / 0,95 / 0,90 | 100 / 100 / 95 / 92 % | 100 / 100 / 95 / 92 % |
| Borde del chorro (mm) | 0 / 1 / 2 / 4 | 100 / 100 / 90 / 75 % | 100 / 100 / 93 / 80 % |
| Pulsos de encoder perdidos | 0 / 10⁻⁴ / 10⁻³ / 10⁻² | 100 / 100 / 100 / 95 % | 100 / 100 / 100 / 100 % |
| Sensor de confirmación que acierta | 1,00 a 0,90 | 100 % | 100 % |

Cada celda sale de unas 100 malas, así que 1 mala es 1 punto. Aun así: si el chorro de la planta saca el 95 % o menos de las piezas centradas, o su borde es de 2 mm o más, el criterio de 99 % no se cumple con ninguna estrategia. Eso es lo que una planta tiene que medir en su banco (ver [ADR 0028](0028-sistema-simulado.md)). El segundo sensor protege de la pérdida de pulsos, no de un chorro flojo. El sensor de confirmación no cambia cuántas malas salen: solo avisa de las que pasan.

### Lo que sigue sin modelarse
Masa, inercia y fricción de la pieza; presión y caudal del aire; piezas superpuestas e interacción entre ellas ([ADR 0018](0018-p0-alimentacion-encimadas.md)); el movimiento de la cinta durante los 15 ms del soplo (se evalúa en su instante central); la respuesta de 1 ms del sensor. Siguen siendo supuestos, no mediciones de una cinta real.

Volver al [árbol](../arbol.md).
