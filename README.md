# Inspección de golillas: qué herramienta usar según las piezas malas que tengas

![Una golilla buena y una mala de MANTA y, al lado, las 149 malas que pide como mínimo demostrar que un inspector pierde menos del 2 %](docs/figuras/v7_portada.png)

Las plantas retiran las golillas defectuosas de una cinta transportadora con una cámara y un soplo de aire. Este repo probó **10 inspectores, 4 de visión clásica y 6 de IA de 2020 a 2025**, con criterios de la industria. **Con los datos públicos de golillas, ninguno demuestra que pierde menos del 2 % de las malas.** Para eso hacen falta **al menos** 149 malas de un tipo, sin perder ninguna (si pierde algunas, más: 523 si pierde 5), y el set público que más trae tiene 74.

Con eso, el resultado es una **guía para cualquier planta: según los datos de piezas malas que tengas, qué herramienta usar y qué te puede demostrar.** Cada herramienta se probó con las dos golillas de MANTA (CVPR 2025), y la guía completa se probó de punta a punta con una pieza de MANTA que sí trae malas de sobra: la tableta roja (sección 2).

> **Alcance.** El proyecto trabaja **solo con datos públicos**: no hay dataset propio ni banco físico ([ADR 0024](docs/adr/0024-v8-demostrar-cumplimiento-y-alcance.md)). Quedan **fuera de alcance** la validación con golillas metálicas, la verificación dimensional y la validación en una línea real. El inspector **detecta anomalías** respecto de piezas buenas; **no verifica tolerancias**: una golilla fuera de medida puede parecerle normal.
>
> **Demostrar no es certificar.** Aquí, un inspector *demuestra* un requisito cuando, en una prueba sellada de una población declarada, la **cota superior unilateral del 95 %** de su tasa de error queda bajo el requisito. Una certificación pediría además R&R, trazabilidad, validar el mecanismo de rechazo y estabilidad en el tiempo, y nada de eso se hace aquí.

## 1. El hallazgo: 10 métodos y ninguno cumple en golillas

![e13 v8: malas detectadas, buenas retiradas y tiempo por pieza de cada método](docs/figuras/e13_estado_del_arte_v8.png)

Re-medición v8 ([ADR 0029](docs/adr/0029-e13-v8-remedicion.md)), con el protocolo corregido tras la auditoría y la semilla 0 (la que decide):

| Método | Familia | Golilla roja: malas detectadas · buenas retiradas | Golilla amarillo-verde: malas · buenas retiradas | ms por pieza en CPU | Clase AIAG |
|---|---|---|---|---|---|
| Clásica (4 rasgos de forma) | Clásica | 36/74 · 1/148 | 26/72 · 2/144 | **13** | ❌ inaceptable |
| Clásica (6 rasgos, con tamaño) | Clásica | 38/74 · 3/148 | 26/72 · 1/144 | **13** | ❌ inaceptable |
| Superficial (nueva en v8) | Clásica | 43/74 · 5/148 | 26/72 · 1/144 | **3** | ❌ inaceptable |
| Forma global (nueva en v8) | Clásica | 35/74 · 1/148 | 28/72 · 8/144 | **5** | ❌ inaceptable |
| PatchCore propio | IA sin entrenamiento | 51/74 · 3/148 | 37/72 · 2/144 | 260 | ❌ inaceptable |
| PatchCore (anomalib) | IA sin entrenamiento | 57/74 · 2/148 | 37/72 · 4/144 | 2.835 | ❌ inaceptable |
| PaDiM | IA sin entrenamiento | 36/74 · 1/148 | 22/72 · 2/144 | 193 | ❌ inaceptable |
| AnomalyDINO | IA sin entrenamiento | 65/74 · 0/148 | 58/72 · 4/144 | no medible¹ | ❌ inaceptable |
| Dinomaly | IA con entrenamiento | **69/74** · 4/148 | 50/72 · 0/144 | 4.535 | ❌ inaceptable |
| WinCLIP | IA con texto | 49/74 · 3/148 | 47/72 · 7/144 | 11.391 | ❌ inaceptable |

¹ No se pudo medir: con 5 vistas, la CPU del servidor se queda sin RAM (8 GB) y el sistema mata el proceso. Con 1 vista tarda 249 ms, más del límite de 100 ms ([ADR 0029](docs/adr/0029-e13-v8-remedicion.md)).

1. **Ninguno cumple el criterio «aceptable» del AIAG.** Hacía falta detectar 73 de 74 y 71 de 72 malas, retirar 7 buenas o menos y tardar 100 ms o menos por pieza (mediana de 50 piezas en la CPU del servidor, 4 hilos, una a la vez; la p95 y la p99 están en `resultados/e13_metodos_v8.csv`, y la sección 3 muestra qué pasa en la línea cuando la cola de latencias llega tarde al soplador). Tampoco cumple ninguna de las semillas 1 y 2, ni los dos híbridos fijados antes de correr: el clásico (16 ms) detecta 44/74 y 27/72, y el que suma Dinomaly, 60/74 y 30/72.
2. **Las clásicas son las únicas que caben en el tiempo (3 a 13 ms), pero no ven bien la superficie.** La superficial, diseñada solo con el sintético, sube la roja de 38 a 43 malas, pero no la amarillo-verde. Mirar solo la vista de arriba no las salva: con 1 vista, las IA que caben en 100 ms (PatchCore propio, 22 ms, y PaDiM, 55 ms) detectan entre 25 y 48 malas de 72–74 ([ADR 0029](docs/adr/0029-e13-v8-remedicion.md), brazo de 1 vista).
3. **La IA ve la superficie, pero no llega al 98 %.** Ordena muy bien las piezas (AUC de hasta 0,994), pero con el umbral calibrado la mejor, Dinomaly, detecta 69/74 y 50/72, y tarda 4,5 s por pieza.
4. **Aunque uno cumpliera, 74 malas no alcanzan para demostrarlo.** Con 0 perdidas, la cota unilateral del 95 % queda en 3,97 % (roja) y 4,08 % (amarillo-verde), sobre el 2 %. Dinomaly en la roja pierde 5 de 74: su cota es **13,7 %**.

**Qué cambió respecto de la v7.** La v7 ([ADR 0017](docs/adr/0017-n0-v2-estado-del-arte.md), tabla en `resultados/e13_metodos.csv`) tenía errores de protocolo: PatchCore y PaDiM sin semilla, Dinomaly cortado a las 2 h a mitad de su calendario, AnomalyDINO sin resultados por un error de memoria que botaba también la detección, y un umbral α = 3 % sin corregir. La v8 los corrige y suma dos clásicas nuevas. Casi todos detectan un poco menos porque el umbral corregido es más exigente (α' ≈ 2 %); con α = 3 % vuelven a los números de la v7 ([e18](resultados/e18_v7_vs_v8.csv)). **La conclusión no cambia.**

**Qué no dice esta tabla.** No demuestra que cada modelo esté en su mejor configuración: todos corrieron con la de defecto, en una GTX 1060 de 6 GB, y Dinomaly con su calendario completo de 5.000 pasos. La v8 es una **re-medición** sobre una prueba que ya se abrió en la v7: sirve para comparar métodos con el mismo protocolo, no como demostración nueva.

**Cómo se probó:** los requisitos salen de normas (AIAG MSA, VDI/VDE/VDMA 2632-3 e ISO/IEC TS 4213), no del autor ([docs/valores.md](docs/valores.md)). El umbral es conformal, calculado solo con buenas y corregido por las que no se pudieron medir. La prueba quedó sellada con la huella SHA-256 de cada imagen antes de abrirla en la v7. El sello garantiza que las imágenes no cambiaron; por sí solo no prueba que no hubo fuga de datos.

## 2. La guía, probada de punta a punta: la tableta roja de MANTA

La tableta roja es la única pieza de MANTA con malas de sobra para el plan del requisito (586 malas, 1.186 buenas de prueba y 2.865 de entrenamiento). Con ella se aplica la guía completa, con todo fijado antes de abrir la prueba ([ADR 0024](docs/adr/0024-v8-demostrar-cumplimiento-y-alcance.md), sección 4): sello SHA-256 de cada imagen, 289 buenas que ajustan y 1.000 que calibran, los métodos de e13 sin tocar, umbral conformal corregido por las no medidas, y una sola corrida.

| Se demuestra | Si, de la prueba sellada |
|---|---|
| No detección < 2 % | pierde 5 malas o menos de 586 |
| Falso rechazo ≤ 5 % | retira 46 buenas o menos de 1.186, contando las no evaluables |

![Tableta roja: malas detectadas por defecto y las dos cotas contra su requisito](docs/figuras/tableta_roja.png)

**Resultado (corrida única del 30 nov, sin desviaciones):**
1. **Falso rechazo ≤ 5 %: demostrado en los 6 métodos de IA.** Retiran de 19 a 32 de las 1.186 buenas; la peor cota unilateral del 95 % es 3,6 %. Es la primera demostración del repo con datos nunca vistos.
2. **No detección < 2 %: no se demuestra en ninguno.** Pierden de 460 a 551 de las 586 malas (cotas de 81 % a 96 %).
3. **El problema es un solo defecto:** la protrusión, que es 524 de las 586 malas. En los otros 5 defectos, Dinomaly detecta el 95 % y AnomalyDINO el 94 %.
4. **El SPRT descarta a los 6 entre la mala 4 y la 6**; la prueba fija necesita revisar 523 para lo mismo.
5. **El corte de Dinomaly a las 2 h no cambia nada.** Con sus 5.000 pasos completos (solo informa) pierde 482 malas en vez de 489, y retira las mismas 19 buenas.

**Por qué se escapa la protrusión (exploratorio, [ADR 0026](docs/adr/0026-observabilidad-protrusion.md)).** No es la resolución ni el recorte: con la foto sin reducir y sin recorte, AnomalyDINO y Dinomaly detectan las mismas protrusiones (70 y 43 de 524, contra 68 y 38). MANTA marca la protrusión como **la pieza entera**: es un cambio de forma global, y los métodos de IA comparan trozos de la imagen, que siguen pareciendo normales. Un detector que solo mira la silueta (`forma`, diseñado con golillas sintéticas) encuentra **251 de 524 (48 %), 3,7 veces más** que la mejor IA. Es una pista, no una demostración: la hipótesis salió después de ver la prueba, y confirmarla pide otra prueba sellada.

Esto no dice nada de golillas. Muestra que el procedimiento de la guía llega a una decisión con datos reales: demuestra lo que se puede (el falso rechazo) y dice cuánto falta en lo que no. Detalle y observaciones en el [ADR 0024](docs/adr/0024-v8-demostrar-cumplimiento-y-alcance.md).

## 3. En la línea: un buen detector puede perderlo todo

![La línea simulada contra el detector solo: malas que pasan según la velocidad de la cinta](docs/figuras/e16_sistema.png)

Un detector se mide con fotos; una planta, con lo que sale de la cinta. Los puntajes y tiempos de cada método de e13 se pasaron por una línea simulada (cámara, cinta con encoder y soplador) a varias velocidades ([ADR 0028](docs/adr/0028-sistema-simulado.md), [#24](https://github.com/camilo-soto-villegas/inspeccion-golillas/issues/24)).

```mermaid
flowchart LR
    C["📷 Cámara"] -->|"la pieza avanza<br/>L / v segundos"| S["💨 Soplador"]
    C --> V["🧠 Visión decide<br/>(latencia)"]
    V -->|"¿llegó antes que la pieza?"| S
```

1. **La línea nunca mejora al detector: solo lo empeora.** Con la clásica (13 ms por pieza), la línea pierde lo mismo que el detector solo, a cualquier velocidad hasta 1.000 mm/s.
2. **Plazo: la decisión tiene que llegar antes que la pieza al soplador.** Dinomaly tarda 4,2 s por pieza en CPU. Sobre unos 59 mm/s de cinta decide tarde y pasan **el 100 % de las malas**, aunque solo pierda el 15 %. Más computadores en paralelo no lo arreglan.
3. **Capacidad: cuántas piezas por segundo procesa la visión.** PaDiM y el PatchCore propio caben en el plazo, pero con un solo proceso de visión a 500 mm/s se arma una cola y del 40 al 72 % de las malas llegan tarde. Con 4 procesos en paralelo desaparece.
4. **Que bajen las buenas retiradas no siempre es buena noticia.** Cuando la decisión llega tarde no se sopla nada, y las buenas retiradas caen a 0 %.

Es una simulación, con latencias medianas de la v7 medidas en un servidor sin GPU y piezas de un set público. Lo que una planta tendría que medir en su banco (latencia p95 y p99, retardo de la válvula, eficacia del chorro) está en el [ADR 0028](docs/adr/0028-sistema-simulado.md); cómo capturar para que el defecto se vea, en [docs/adquisicion.md](docs/adquisicion.md).

## 4. La guía: qué datos tienes, qué herramienta usas

```mermaid
flowchart TD
    Q["¿Qué datos de piezas malas tienes?"] --> S1{"¿149 malas o más de un tipo,<br/>nunca vistas por el inspector?<br/>(el mínimo, sin perder ninguna)"}
    S1 -->|sí| T1["S1 · Plan (n, c) con curva OC<br/>y cota unilateral"]
    S1 -->|no| S2{"¿60 malas o más,<br/>con el tamaño de cada defecto?"}
    S2 -->|sí| T2["S2 · Curva POD<br/>(MIL-HDBK-1823A) · exploratoria"]
    S2 -->|no| S3{"¿Algunas malas,<br/>repartidas en varios sets o tipos?"}
    S3 -->|sí| T3["S3 · Modelo jerárquico<br/>con assurance · exploratorio"]
    S3 -->|no, solo buenas| T4["S4 · Umbral conformal<br/>y falso rechazo"]
    T2 & T3 & T4 --> T5["S5 · Piloto en la línea<br/>con prueba secuencial (SPRT) calibrada"]
```

| Situación | Herramienta | Qué demuestra | Qué mostró en MANTA |
|---|---|---|---|
| **S1** · 149 malas o más de un tipo, nunca vistas | Plan (n, c) con su curva OC y cota unilateral de Clopper-Pearson | Que el inspector pierde menos del 2 % de las malas (cota unilateral del 95 %) | No se puede aplicar a golillas: MANTA trae 74 y 72. Sí a la tableta roja (586) |
| **S2** · 60 malas o más con el tamaño de cada defecto (40 si el inspector da un puntaje) | Curva POD · **exploratoria** | Desde qué tamaño la POD estimada es ≥ 90 % (cota 95 %, a90/95), y dónde poner el umbral | Ningún método tiene una POD estimada ≥ 90 % (cota 95 %) para un defecto de tamaño común |
| **S3** · Pocas malas, repartidas en varios sets o tipos | Modelo bayesiano jerárquico con assurance · **exploratorio** | Qué no detección esperar en un tipo nuevo y cuántas malas pediría su piloto | Ningún método llega al 50 % de assurance: primero hay que mejorar el detector |
| **S4** · Solo buenas | Umbral conformal y falso rechazo **total** (con las no medidas) | Cuántas buenas bota, con su cota unilateral. La detección no: sin malas no se puede | Protocolo fijado; espera a los finalistas de la v6 |
| **S5** · La línea ya funciona y se juntan malas en producción | Prueba secuencial de Wald (SPRT), **calibrada de forma exacta** | Aceptar o rechazar con menos malas que una prueba de tamaño fijo, con riesgos reales ≤ 5 % | Rechaza 13 de 14 inspectores entre la mala 10 y la 65 |

S5 sirve después de cualquiera de las otras: es cómo se junta, en la planta, la evidencia que falta. La guía y su pre-registro están en el [ADR 0023](docs/adr/0023-v7-preregistro-guia-por-datos.md); lo que significa «demostrar» y el plan (n, c), en el [ADR 0024](docs/adr/0024-v8-demostrar-cumplimiento-y-alcance.md). El análisis de la v7 se pre-registró, pero los datos de e13 ya eran conocidos: sus resultados en MANTA son **exploratorios**, no una confirmación independiente. La confirmación es la tableta roja.

## 5. Lo que mostró cada herramienta en MANTA

### S1 · Plan (n, c) y curva OC
Un plan dice: revisa n malas y acepta el inspector si pierde c o menos. Con 149 malas y ninguna perdida, la cota unilateral del 95 % de la no detección queda bajo el 2 %, porque (1 − 0,02)^149 ≤ 0,05. **149 es el mínimo, no el plan recomendado:** exigir cero fallas rechaza muy seguido a inspectores buenos. La curva OC muestra con qué probabilidad aprueba cada plan según lo que pierde el inspector de verdad.

![Curva OC: probabilidad de aprobar según la no detección real, para cada plan (n, c)](docs/figuras/plan_oc.png)

| Plan (n, c) | Demuestra | Aprueba a uno que pierde el 0,5 % | Aprueba a uno que pierde el 1 % |
|---|---|---|---|
| (149, 0) | < 2 % | 47 % | 22 % |
| (523, 5) | < 2 % | **95 %** | 58 % |
| (1.567, 22) | < 2 % | 100 % | **95 %** |
| (386, 12), el plan fijo de la v7 | < 5 %, **no** < 2 % | 100 % | 100 % |

Ningún set público de golillas llega a 149, ni sumando las dos de MANTA (146), que además son tipos distintos ([ADR 0021](docs/adr/0021-v6-datos-sin-fotos-propias.md)). Fuente: `resultados/planes_muestreo.csv` y `scripts/plan_muestreo.py`.

### S2 · Curva POD: desde qué tamaño detecta el inspector (exploratoria)
> Exploratoria: mezcla tipos de defecto, mide en píxeles y no en mm, y usa los datos de e13, ya vistos.

La curva POD (del MIL-HDBK-1823A) dice qué probabilidad tiene el inspector de detectar un defecto según su tamaño. El tamaño sale de la máscara que los autores de MANTA dibujaron sobre cada mala.

![Curva POD de cada método en las dos golillas de MANTA](docs/figuras/v7_c1_pod.png)

1. **Ningún método tiene una POD estimada ≥ 90 % (cota 95 %) para un defecto de tamaño común.** Solo 4 de las 14 curvas (7 métodos × 2 golillas) llegan a un a90/95 dentro de los tamaños medidos. La mejor es Dinomaly en la amarillo-verde: POD estimada ≥ 90 % (cota 95 %) desde 3.142 px, y solo 18 de 72 malas tienen un defecto así de grande. Es una probabilidad estimada bajo los supuestos del modelo, no una garantía para cada pieza. La mitad de los defectos mide menos de 1.014 px en la roja y de 1.234 px en la amarillo-verde.
2. **Las 14 curvas mezclan tipos de defecto.** Con el mismo tamaño, una raya y un fragmento no se detectan igual: en la amarillo-verde, Dinomaly detecta 1 de 12 rayas, cuando su tamaño hacía esperar 6. Una planta necesitaría una curva por tipo de defecto, con unas 60 malas de cada tipo.
3. **La clásica mira solo una de las 5 vistas.** Cerca de la mitad de las malas que pierde tienen el defecto en otra vista.

![Falso positivo contra a90/95 al mover el umbral](docs/figuras/v7_c3_umbral.png)

4. **Mover el umbral no lo arregla.** Con hasta un 5 % de buenas retiradas, lo mejor es Dinomaly: 24 de 74 malas en la roja y 21 de 72 en la amarillo-verde tienen un defecto sobre su a90/95.
5. **Llevar a90/95 a la mitad de los defectos cuesta caro.** Con las IA que llegan, hay que retirar entre el 5 % y el 37 % de las buenas. Con la clásica roja, el 84 % y el 97 %. 7 de las 14 curvas no llegan nunca.
6. **a90/95 no se mira solo.** Puede mejorar con un umbral más estricto que detecta menos malas, porque el análisis premia perder solo las chicas. Siempre va junto a la tasa de detección.

Resultados: `resultados/v7_c1_pod.csv`, `v7_c3_umbral.csv` y `v7_c3_resumen.csv`.

### S3 · Modelo jerárquico: ¿sirve lo que se vio en otros sets? (exploratorio)
> Exploratorio: junta sets con montajes, materiales y criterios distintos.

Junta cómo le fue a cada método en 5 sets de golillas (las 2 de MANTA, saksit, Edge Impulse y Washer Classifier) y estima cómo le iría con un tipo nuevo. La «assurance» es la probabilidad de que un piloto con n malas termine demostrando el 2 %.

![Modelo jerárquico: pérdidas por set, tipo nuevo y assurance](docs/figuras/v7_c2b_jerarquico.png)

1. **Ningún método llega al 50 % de assurance, ni con 500 malas en el piloto.** El mejor es PatchCore: el 16 % de los pilotos saldría bien.
2. **Un mismo método cambia mucho de un set a otro.** PatchCore pierde el 0 % de las malas en saksit y cerca del 50 % en Edge Impulse. Por eso la probabilidad de que un tipo nuevo quede bajo el 2 % va de 0,01 a 0,18 según el método.
3. **Lectura para una planta:** con estos detectores no se puede pedir prestada evidencia de otros sets. No conviene gastar en un piloto antes de mejorar el detector.

Resultados: `resultados/v7_c2b_metodos.csv`, `v7_c2b_sets.csv` y `v7_c2b_assurance.csv`.

### S4 · Solo buenas: el falso rechazo
Sin malas no se puede medir la detección, pero sí cuántas buenas bota el inspector. El falso rechazo que cuenta es el **total**: las buenas que el inspector retira por decisión más las que no pudo medir, que también se retiran. Por eso el α del umbral se corrige por las no medidas (`alfa_con_no_medidas`, [#7](https://github.com/camilo-soto-villegas/inspeccion-golillas/issues/7)). En MANTA, con las 148 y 144 buenas de prueba, la cota bilateral alta del falso positivo con el umbral de e13 va del 5,8 % al 12,4 %: con tan pocas buenas no hay certeza de cumplir el 5 % del AIAG. Para eso están las buenas nuevas de la MANTA completa, nunca vistas: con 1.498 en la roja, un inspector demuestra un falso rechazo de 5 % o menos si retira 58 o menos. Ese protocolo (D3 del [ADR 0021](docs/adr/0021-v6-datos-sin-fotos-propias.md)) quedó fijado antes de abrir esas fotos, y se corre cuando la v6 tenga finalistas.

### S5 · Piloto secuencial: cuántas malas revisar antes de decidir
En el piloto, las malas se revisan de a una y se decide apenas la evidencia alcanza. Este plan acepta un inspector que pierde el 2 % y rechaza uno que pierde el 5 % (los límites «aceptable» y «marginal» del AIAG): **demuestra < 5 %, no < 2 %**. Para el requisito del 2 % el plan es otro (p₀ = 0,5 %, p₁ = 2 %, tope en 523 con c = 5), y es el que se usó con la tableta roja. Los límites de Wald dejaban los riesgos reales en 5,81 % y 6,77 %; **calibrados de forma exacta** (a = 4,33, b = −4,49) quedan en 5 % o menos ([#3](https://github.com/camilo-soto-villegas/inspeccion-golillas/issues/3)).

![Prueba secuencial de Wald: el plan y la repetición sobre MANTA](docs/figuras/v7_c2a_sprt.png)

1. **Descarta rápido un inspector malo.** Repetido sobre MANTA, rechaza 13 de los 14 inspectores (7 métodos × 2 golillas) entre la mala 10 y la 65. e13 necesitó las 74 o 72 para llegar a lo mismo. Dinomaly en la roja queda sin decisión.
2. **Aceptar uno bueno pide más malas:** **145** como mínimo, sin perder ninguna, y 299 en promedio si pierde justo el 2 %. Una prueba de tamaño fijo con los mismos riesgos pide 386: el SPRT ahorra **23 %** de las malas con un inspector que pierde el 2 % y **39 %** con uno que pierde el 5 %.

Resultados: `resultados/v7_c2a_plan.csv` y `v7_c2a_manta.csv`.

## 6. Qué le diría a un fabricante

Esto vale para **golillas plásticas de MANTA**, en su montaje. Un fabricante con piezas metálicas tendría que comprobar con sus propias piezas, al menos, el falso rechazo con buenas nunca vistas (S4) y la no detección con un plan (n, c) en una prueba sellada (S1), antes de confiar en estos números.

1. **Primero, mejora el detector.** Con los métodos probados, ningún piloto tiene buenas chances de salir bien: ninguno llega al 50 % de assurance (S3). Medir antes de eso gasta piezas malas, que son las escasas.
2. **Cuántas piezas necesitas,** según lo que quieras demostrar:

   | Quieres demostrar | Piezas | De dónde sale |
   |---|---|---|
   | Que pierde menos del 2 % de las malas | 149 malas de un tipo sin perder ninguna, como mínimo; 523 perdiendo 5 o menos, para aprobar al 95 % a uno que pierde el 0,5 % | Plan (n, c) y curva OC ([ADR 0024](docs/adr/0024-v8-demostrar-cumplimiento-y-alcance.md)) |
   | Desde qué tamaño detecta el 90 % | 60 malas con su tamaño, de cada tipo de defecto (40 si el inspector da un puntaje), y 3 veces más buenas | MIL-HDBK-1823A, 4.5.2.2 ([ADR 0022](docs/adr/0022-v7-certificar-con-pocas-malas.md)) |
   | Que bota 5 % de las buenas o menos | 1.498 buenas nunca vistas, retirando 58 o menos | Clopper-Pearson (D3 del [ADR 0021](docs/adr/0021-v6-datos-sin-fotos-propias.md)) |
   | Aceptar o rechazar en un piloto (< 5 %) | Rechazar uno malo: de 10 a 65 malas en MANTA. Aceptar uno bueno: 145 malas o más, 299 en promedio, tope de 386 | SPRT calibrado ([#3](https://github.com/camilo-soto-villegas/inspeccion-golillas/issues/3), [ADR 0024](docs/adr/0024-v8-demostrar-cumplimiento-y-alcance.md)) |

3. **Qué umbral usar.** Uno conformal, calculado solo con buenas, que es lo que una planta tiene en abundancia. Unas 64 buenas bastan para que la IA ordene bien las piezas. Hay que recalibrarlo por tipo de golilla y probablemente por lote: en Edge Impulse, con el umbral de otro lote, PatchCore retiró de 10 a 20 de 88 buenas (e12). Si tienes malas con su tamaño, la curva de la figura de S2 dice cuántas buenas cuesta llevar a90/95 a cada tamaño de defecto.
4. **Cuánto cuesta equivocarse.**
   - **Botar buenas:** llevar a90/95 a la mitad de los defectos de MANTA cuesta retirar del 5 % al 37 % de las buenas con la IA. Con la clásica, del 84 % al 97 % en la roja, y en la amarillo-verde no se llega.
   - **Dejar pasar malas:** el mejor método de e13, en su mejor golilla, puede estar perdiendo hasta el 11,9 % de las malas (cota unilateral del 95 %).
   - **Equivocarse en el piloto:** calibrado, el SPRT rechaza a lo más el 5 % de las veces a un inspector que pierde el 2 %, y acepta a lo más el 5 % de las veces a uno que pierde el 5 %.
   - **Exigir cero fallas:** a un inspector que pierde el 1 % lo aprueba solo el 22 % de las veces (0,99^149).
5. **Antes del algoritmo, la captura.** Si el defecto no se ve en la foto, ningún inspector lo encuentra: la luz y la resolución para cada tipo de defecto están en [docs/adquisicion.md](docs/adquisicion.md).
6. **El tiempo de la visión decide tanto como su precisión.** Mide la latencia p95 en el equipo que vas a comprar y compárala con el plazo de tu línea (distancia cámara-soplador dividida por la velocidad de la cinta). Un detector que llega tarde deja pasar todo (sección 3).

### Cómo armaría una línea real

Los resultados de la v8 dicen que **sumar más filtros de visión no resuelve el problema**. Los híbridos detectaron menos que Dinomaly solo, porque cada filtro adicional obliga a subir el umbral de todos. Lo que falla es casi siempre la **protrusión** (524 de 586 malas), un cambio de forma de toda la pieza. Un detector de silueta encontró 3,7 veces más protrusiones que la mejor IA. Por eso propongo medir geometría antes que sumar algoritmos:

```mermaid
flowchart LR
    A[Golillas<br/>desmontadas] --> B[Alimentador<br/>vibratorio:<br/>de a una y planas]
    B --> C{Forma<br/>contraluz o láser}
    C -- fuera de medida --> R[Retirar]
    C -- en medida --> D{Superficie<br/>luz rasante,<br/>dos caras}
    D -- defecto --> R
    D -- dudosa o<br/>no evaluable --> E[Segunda pasada<br/>o revisión humana]
    D -- buena --> OK[Aprobada]
    E --> R
    E --> OK
```

1. **Separarlas antes de mirarlas.** El mejor punto de inspección es donde se desmontan. Un alimentador vibratorio las deja de a una, planas y separadas, así se ven las dos caras y el borde.
2. **La forma, con física.** Una cámara a contraluz da una silueta nítida, y un láser mide si la golilla está plana. Incluso una ranura calibrada que la golilla pasa o no pasa sirve. Es rápido y determinista, y no necesita fotos de malas para ajustarse.
3. **La superficie, con la luz correcta.** Las rayas y abolladuras que todos perdieron son casi del tono de la golilla. Con luz rasante (campo oscuro) se ven como bordes brillantes ([docs/adquisicion.md](docs/adquisicion.md)).
4. **En cascada, no en paralelo.** Primero el filtro rápido de forma (las clásicas tardan de 3 a 13 ms). La IA, que tarda de 0,2 a 11 s por pieza en CPU, revisa solo lo que pasó el primer filtro. Las dudosas y las no evaluables van a una segunda pasada, que baja las buenas botadas sin perder malas.
5. **Prevenir antes que detectar.** La protrusión es material de más en el borde: en plástico sale del molde y en metal, del troquel. Vigilar el desgaste del molde o del troquel con control estadístico (SPC) baja las malas en origen.

Son recomendaciones de ingeniería, no resultados medidos: ninguna se probó en este repo (**no verificado**). La 2 y la 3 se apoyan en lo que mostraron `forma` y las malas que todos perdieron. La 4 se apoya en los tiempos de e13 y en la línea simulada (e16). Para demostrar cualquiera de ellas hacen falta piezas malas reales de la planta (tabla del punto 2).

> **Hasta dónde llega este resultado.**
> - Las golillas de MANTA son **de plástico moldeado**, no de metal: el resultado se traslada solo a medias a golillas metálicas.
> - **Licencia de MANTA:** figshare marca CC BY 4.0 y el sitio del proyecto, CC BY-NC-SA 4.0; se respeta la más restrictiva. Sirve para este repo abierto, no para un cliente comercial. Para una planta haría falta un set nuevo de la golilla real.
> - **La cota a90/95 depende de un valor que el handbook no escribe.** El MIL-HDBK-1823A (apéndice G) arma la cota con el contorno de verosimilitud del 95 %, sin dar el valor crítico. Aquí se usó χ²₁(0,90) = 2,706, que cubrió el 94,7 % en 300 simulaciones. Con el contorno conjunto, más ancho, solo Dinomaly en la amarillo-verde queda dentro del rango (5.396 px). Fuente: ADR 0023, C1.

---

## Pruébalo
1. Instala [Python](https://www.python.org/downloads/) 3.11 o más nuevo.
2. Descarga el proyecto:
   ```bash
   git clone https://github.com/camilo-soto-villegas/inspeccion-golillas.git
   cd inspeccion-golillas
   ```
3. Crea un entorno e instala:
   ```bash
   python -m venv .venv && source .venv/bin/activate
   pip install -e ".[dev]"
   ```
4. Calcula cuántas malas pide cada plan (menos de un segundo):
   ```bash
   python scripts/v7_tamanos_muestra.py
   ```
   La primera línea es el mínimo de 149, y la segunda, la prueba fija de 386 malas y el piloto secuencial con la aproximación de Wald (218 y 163). El cálculo exacto del SPRT calibrado, con el corte a las 386, da 299 y 237 (`python scripts/sprt_exacto.py`).
5. Inspecciona una foto con el inspector clásico de la v1:
   ```bash
   python -m golillas data/real/malas/m01.jpg data/real/buenas/b01.jpg
   ```
   Verás algo así:
   ```text
   RETIRAR       data/real/malas/m01.jpg  (puntaje 72.0 / umbral 17.4, 35 ms)
                 · contorno exterior irregular (deformada o con muesca) (fourier_ext: 7 desv.)
                 · borde del agujero dañado o cortado (desv_int_p95: 4 desv.)
   APROBADA      data/real/buenas/b01.jpg  (puntaje 5.0 / umbral 17.4, 13 ms)
   ```
   Hay cuatro veredictos: **APROBADA**, **RETIRAR**, **SIN PIEZA** (cuadro vacío) y **NO EVALUABLE** (no se pudo medir). Solo APROBADA deja pasar la pieza.
6. Para conectarlo a un programa de la línea, agrega `--json`: imprime una línea por foto con el veredicto, el puntaje, el umbral, las razones y los milisegundos. El código de salida es **0** si todas las fotos se inspeccionaron (el veredicto va en la salida), **2** si alguna no se pudo leer y **1** si el comando está mal escrito.
   ```bash
   python -m golillas --json data/real/malas/m01.jpg
   ```
7. Corre las pruebas automáticas: `pytest`.

## Glosario corto
- **Golilla**: arandela plana, un anillo con un agujero.
- **Inspector**: el sistema (cámara y programa) que decide si una pieza sigue o se retira.
- **Demostrar cumplimiento**: en una prueba sellada, la cota unilateral del 95 % de la tasa de error queda bajo el requisito. **No es certificar**, que pide además R&R, trazabilidad y estabilidad.
- **Plan (n, c) y curva OC**: revisar n malas y aceptar si se pierden c o menos; la curva OC da la probabilidad de aceptar según lo que el inspector pierde de verdad.
- **AIAG MSA**: manual de la industria automotriz para evaluar sistemas de medición. Su criterio «aceptable» pide no dejar pasar más del 2 % de las malas ni retirar más del 5 % de las buenas.
- **Clopper-Pearson**: intervalo de confianza exacto para una tasa, como la de malas perdidas.
- **Curva POD**: probabilidad de detectar un defecto según su tamaño. **a90/95** es el tamaño desde el que la POD estimada es ≥ 90 %, con cota del 95 %.
- **SPRT**: prueba secuencial de Wald. Revisa las piezas de a una y para apenas puede decidir.
- **Assurance**: la probabilidad de que un piloto termine demostrando lo que se busca.
- **Umbral conformal**: un umbral calculado con buenas que garantiza, en promedio, la tasa de falsas alarmas que se pide (aquí, 3 %).
- **AUC**: qué tan bien ordena un método las piezas, de malas a buenas; 1 es perfecto y 0,5 es azar.
- **Plazo**: el tiempo que tiene la visión para decidir antes de que la pieza llegue al soplador. Si decide tarde, la pieza pasa.
- **Capacidad**: cuántas piezas por segundo procesa la visión. Si llegan más, se arma una cola.
- **Híbrido**: varios detectores juntos; la pieza se retira si cualquiera la marca o no la puede medir.
- **NO EVALUABLE**: el inspector no pudo medir la pieza. Nunca se aprueba: se retira o va a revisión manual.
- **Exploratorio**: un análisis que explica o sugiere algo, pero no lo demuestra, porque usa datos ya vistos.
- **ADR**: nota corta que registra una decisión, sus opciones y su evidencia.

El glosario completo está en [docs/glosario.md](docs/glosario.md).

## El camino, de la v1 a la v8
Cada versión destapó un límite y llevó a la siguiente.

| Versión | Qué se hizo | Qué destapó |
|---|---|---|
| **v1** | Rehacer en Python un inspector MATLAB, con 21 fotos propias | Funciona en su montaje (6/6 malas), pero no se traslada a fotos ajenas |
| **v2** | Clásica contra redes neuronales, y una prueba ciega con 191 fotos de Edge Impulse | La clásica detecta el 31 % de las malas ajenas; PatchCore, el 67 % |
| **v3 y v4** | Varios montajes y el umbral conformal | Con 15 buenas propias no se calibra ese umbral |
| **v5** | Estado del arte en MANTA (e13): 8 métodos, prueba sellada y corrida única | Ninguno cumple el AIAG |
| **v6** | Un embudo para elegir sin gastar datos, y la búsqueda de un set con 149 malas | No se identificó un set público de golillas que cumpliera todos los criterios |
| **v7** | La guía por situación de datos (S1 a S5), probada con MANTA | Primero hay que mejorar el detector |
| **v8** | Qué es «demostrar», solo datos públicos, la guía probada con la tableta roja de MANTA, y el estado del arte re-medido con el protocolo corregido | El falso rechazo se demuestra; la no detección no, por un solo defecto. Re-medidos, 10 métodos y 2 híbridos: ninguno cumple |

![Fotos reales juzgadas por el inspector de la v1](docs/figuras/portada.png)

![La línea simulada: la cámara marca la golilla mala y el soplador la retira](docs/figuras/e07_linea.gif)

### Lo que logró la v1, con 21 fotos propias
| | Resultado |
|---|---|
| Golillas malas reales detectadas (cada foto probada sin haberla visto al calibrar) | **6 de 6** |
| Golillas buenas reales retiradas por error | **0 de 15** |
| Las mismas fotos giradas y en espejo (prueba de invariancia: siguen siendo 6 malas y 15 buenas físicas, no 147 observaciones independientes) | **42/42 malas y 0/105 buenas retiradas** |
| 600 golillas sintéticas con 6 tipos de defecto | **100 % detectadas, 3 % de falsas alarmas** |
| Tiempo por golilla en un PC sin tarjeta gráfica | **≈ 36 ms** |
| Línea simulada con encoder | **100 % de las malas fuera de la cinta hasta ≈ 1.000 piezas por minuto** |
| **Prueba ciega: 191 fotos de otro laboratorio** (Edge Impulse), calibrando con sus buenas | **32 de 103 malas (31 %) y 1 de 88 buenas retiradas.** Una red de anomalías (PatchCore) detecta 69 de 103 |

Las 21 fotos reales sirvieron para **elegir** técnicas y también para **informar** los números de las primeras filas: son una validación, no una prueba ciega. Con solo 6 malas, "6 de 6" significa "ninguna falla en esta muestra" (intervalo de confianza al 95 %: 54–100 %), no "nunca falla". La prueba ciega con fotos ajenas muestra el límite: el sistema funciona en su montaje, pero no se traslada a otro sin rediseñar el enfoque ([ADR 0013](docs/adr/0013-datos-publicos.md)).

### Cómo funciona la cadena clásica

```mermaid
flowchart LR
    F["📷 Foto"] --> P1["1 · Corregir la luz"]
    P1 --> P2["2 · Separar pieza y fondo"]
    P2 --> P3["3 · Encontrar los bordes<br/>(décimas de píxel)"]
    P3 --> P4["4 · Medir los dos círculos"]
    P4 --> P5["5 · Calcular 4 números de forma"]
    P5 --> P6{"6 · ¿Se parece<br/>a las buenas?"}
    P6 -->|sí| OK["✓ Sigue en la cinta"]
    P6 -->|no| NO["✗ El encoder calcula cuándo llega<br/>a la boquilla y se sopla"]
```

Los 4 números de forma son: cuánto material falta o sobra en el anillo, cuánto se corre el agujero del centro, qué tan irregular es el contorno exterior y qué tan dañado está el borde del agujero. Cuando el sistema retira una pieza, dice cuál de los cuatro la delató.

### Cómo se decidió cada paso
El diseño va de lo general a lo particular: primero el objetivo (N0), luego el enfoque (N1), luego los pasos (N2) y, en cada paso, todas las técnicas candidatas probadas con los mismos datos (N3). Cada decisión tiene un registro corto (ADR) con su tabla y su gráfico.

- **Contra qué se compara.** Las reglas del proyecto MATLAB original acertaban 21/21, pero en las mismas fotos con que se ajustaron. Con fotos que no habían visto, detectan 5 de 6 malas y retiran 38 % de las buenas sintéticas ([ADR 0003](docs/adr/0003-n1-linea-base-matlab.md)).
- **Clásica o red neuronal.** Con solo 21 fotos reales, la visión clásica detecta 6/6 malas. Las redes recibieron un ajuste justo: hiperparámetros elegidos con sintéticas de validación, PatchCore con coreset. Aun así, la red ResNet-18 detecta 5/6 y la de anomalías 4/6. La red ResNet-18 ordena tan bien como la clásica (AUC 1,0): lo que le falla es el umbral ([ADR 0004](docs/adr/0004-n1-enfoque.md)).

  ![Clásica contra redes neuronales con ajuste justo](docs/figuras/e09_enfoques.png)

- **Prueba ciega con fotos ajenas.** En 191 fotos de Edge Impulse, que no se usaron para elegir nada, la clásica detecta 31 % de las malas y PatchCore 67 % (AUC 0,75 contra 0,95). Un tercio de esas «malas» son otra pieza, como golillas de agujero chico o rectangulares, y la clásica no mide tamaño. Además, no ve los cortes finos de las golillas de presión ([ADR 0013](docs/adr/0013-datos-publicos.md)).

  ![Prueba ciega con Edge Impulse](docs/figuras/e10_prueba_ciega.png)

- **v3 y v4.** Ningún candidato cumplió. PatchCore ordena muy bien, y con el umbral conformal de la v4 detecta 86 de 100 malas en Kaggle sin retirar buenas. Pero con solo 15 buenas propias no se puede calibrar ese umbral ([ADR 0014](docs/adr/0014-n1-v3-varios-montajes.md), [ADR 0015](docs/adr/0015-n1-v4-opciones.md)). Una sesión de fotos propias se propuso y se descartó ([ADR 0016](docs/adr/0016-n1-v5-fotos-propias.md)).

  ![Kaggle: el umbral de la v3 contra el conformal de la v4](docs/figuras/e12_umbral_kaggle.png)

- **v5, el estado del arte (e13).** 8 métodos en las dos golillas de MANTA, con 289–292 buenas que calibran y 222 y 216 piezas de prueba por tipo. Prueba sellada y corrida única en el servidor: 382 minutos, con la GPU reservada. Dinomaly se entrenó con lotes de 8 en vez de 32 y se cortó a las 2 h, así que su resultado es una cota inferior. AnomalyDINO se quedó sin memoria de la GPU al medir su tiempo. En la única golilla metálica (Roboflow saksit), PatchCore, AnomalyDINO y Dinomaly detectan las 17 malas, pero con 17 malas no se puede demostrar el 98 % ([ADR 0017](docs/adr/0017-n0-v2-estado-del-arte.md)). Hay malas que todos pierden: 3 abolladuras, 7 rayas, 2 manchas y 1 grieta, casi del tono de la golilla.

  ![Golilla amarillo-verde: las malas que ningún método detecta en e13](docs/figuras/e13_perdidas_amarillo_verde.png)

- **v6, elegir sin gastar datos.** Un embudo que descarta lo imposible antes de la prueba final: requisitos del cliente, licencias, cotas baratas de tiempo y memoria, mejor detección posible en datos de desarrollo y una prueba sellada con 1 a 3 finalistas ([ADR 0019](docs/adr/0019-v6-metodo-de-seleccion.md)). El [catastro](docs/estado-del-arte.md#8-lo-que-e13-no-compara-catastro-de-la-v6-por-familia-28-nov-2026) ya pasó por ese embudo los 33 modelos de anomalib 2.7.1. Para la prueba sellada nueva hacían falta 149 malas por tipo, y dos búsquedas no identificaron un set público de golillas que cumpliera todos los criterios de elegibilidad ([ADR 0021](docs/adr/0021-v6-datos-sin-fotos-propias.md)).
- **v7, la guía.** Se buscaron herramientas que validen un inspector con menos malas, se eligieron tres (curva POD, SPRT y jerárquico con assurance) y se fijó cada análisis en un commit antes de correrlo ([ADR 0022](docs/adr/0022-v7-certificar-con-pocas-malas.md), [ADR 0023](docs/adr/0023-v7-preregistro-guia-por-datos.md)).
- **v8, demostrar y re-medir.** Se fijó qué significa «demostrar» y el alcance de solo datos públicos ([ADR 0024](docs/adr/0024-v8-demostrar-cumplimiento-y-alcance.md)), se probó la guía con la tableta roja ([ADR 0026](docs/adr/0026-observabilidad-protrusion.md)) y se simuló la línea con cada detector ([ADR 0028](docs/adr/0028-sistema-simulado.md)). Con los errores de la auditoría corregidos, se re-midió el estado del arte con 3 semillas, 10 métodos y 2 híbridos fijados antes de correr: ninguno cumple, igual que en la v7 ([ADR 0029](docs/adr/0029-e13-v8-remedicion.md)).

El árbol completo de decisiones está en [docs/arbol.md](docs/arbol.md).

---

## Detalle técnico

### Estructura
```text
golillas/            el paquete: cadena clásica (preproceso … decision), inspector y CLI, linea (simulador por
                     eventos), fusion (híbridos), estadistica, conjuntos (cargadores), sello y
                     metodos/ (clásica, superficial, forma, PatchCore propio y anomalib)
golillas/tipos/      el perfil de cada tipo de golilla (vista de arriba, polaridad, escala)
experimentos/        un script por decisión (e00–e17); cada uno escribe su CSV y su gráfico
scripts/             descarga y sello de datasets, embudo, galería, calibración del inspector y los análisis
                     de la v7 (v7_*.py)
resultados/          CSV de cada experimento, con un .meta.json al lado (commit, comando, semilla, versiones),
                     y decisiones.json (lo que ganó y con qué criterio)
docs/                ADR, árbol, estado del arte, valores, adquisición, créditos y glosario; se abre en Obsidian
data/real/           21 fotos propias (15 buenas, 6 malas)
data/sellos/         huellas SHA-256 de las particiones de los datasets públicos (sin imágenes)
tests/               274 pruebas (las lentas se saltan con -m "not lento")
```

### Reproducir los experimentos
Los scripts de `experimentos/` se corren desde esa carpeta. De e00 a e10, cada uno lee la decisión del anterior en `resultados/decisiones.json`.

| Script | Decide |
|---|---|
| `e00b_referencia_real.py` | silueta de referencia de las fotos reales |
| `e01_preproceso_segmentacion.py` | P1 y P2 |
| `e03_bordes.py` · `e04_medicion.py` · `e05_rasgos.py` | P3, P4 y P5 |
| `e06_decision.py` | P6 y `golillas/calibracion.json` |
| `e07_linea.py` | P7, gráficos y GIF de la línea |
| `e00_linea_base_matlab.py` | línea base MATLAB |
| `e08_enfoques.py` · `e09_ajuste_redes.py` | N1: clásica contra redes (con GPU) |
| `e10_prueba_ciega.py` | prueba ciega con Edge Impulse; no decide |
| `e11_n1_v3.py` · `e12_n1_v4.py` | N1 v3 y v4 (ADR 0014 y 0015) |
| `e13_estado_del_arte.py` | N1 v5: estado del arte en MANTA (necesita `pip install -e ".[sota]"`; GTX 1060: 6,4 h). Con `--informa`, `--pocas` y `--figuras`, lo que solo informa |
| `e14_tableta_roja.py` | la guía de punta a punta con la tableta roja: corrida única pre-registrada (ADR 0024) |
| `e15_observabilidad.py` | por qué se escapa la protrusión: geometría de las máscaras (`--geometria`) y resolución de origen (`--resolucion`); exploratorio (ADR 0026) |
| `e16_sistema.py` | el sistema simulado con cada detector de e13: plazo, capacidad y soplo (ADR 0028) |
| `e17_hibridos.py` | los híbridos por fusión Bonferroni conformal, desde los puntajes guardados (ADR 0027 y 0029) |
| `../scripts/combinaciones.py` | embudo del ADR 0019 sobre los puntajes de e13 (solo informa) |
| `../scripts/galeria.py` | galería de las malas que ningún método detecta (necesita MANTA) |
| `portada.py` | la imagen de la v1 |

Los análisis de la v7 se corren desde la raíz del repo y solo informan ([ADR 0023](docs/adr/0023-v7-preregistro-guia-por-datos.md)):

| Script | Qué hace | Datos |
|---|---|---|
| `scripts/v7_tamanos_muestra.py` | cuenta de 149, prueba fija y SPRT | ninguno |
| `scripts/v7_c1_areas.py` | área de cada defecto desde las máscaras | MANTA (escribe `v7_c1_areas.csv`) |
| `scripts/v7_c1_pod.py` | C1: curva POD por método y golilla | CSV del repo |
| `scripts/v7_c3_umbral.py` | C3: falso positivo contra a90/95 al mover el umbral | CSV del repo |
| `scripts/v7_c2a_sprt.py` | C2a: plan del piloto secuencial y repetición sobre MANTA | CSV del repo |
| `scripts/v7_c2b_jerarquico.py` | C2b: modelo jerárquico y assurance | CSV del repo |
| `scripts/v7_portada.py` | la portada de este README | MANTA |

### Decisiones y métricas de la v1
| Paso | Técnica elegida | Métrica |
|---|---|---|
| P1 Preprocesado | dividir por el fondo estimado | IoU medio 0,946 sobre 11 segmentaciones |
| P2 Segmentación | Otsu | IoU 0,975; topología correcta en 100 % de las buenas; 4 ms |
| P3 Bordes | subpíxel por gradiente | error de radio 0,09 px; dispersión 0,16 px |
| P4 Medición | RANSAC + reajuste geométrico | 0,13 px en buenas; 0,26 px con defecto |
| P5 Rasgos | relleno del anillo, excentricidad, Fourier exterior, desviación interior p95 | AUC 0,998 sintético; 1,0 real |
| P6 Decisión | Mahalanobis con umbral de Hotelling (una clase) | 6/6 y 0/15 dejando una fuera |
| P7 Línea | encoder de 0,1 mm | 100 % retiradas hasta 1.500 mm/s |

### Licencia y créditos
Código MIT ([LICENSE](LICENSE)). Las 21 fotos propias vienen del proyecto MATLAB original. Los datasets públicos no se suben: se bajan con `scripts/descargar_datos.py`, y sus licencias están en [data/ATRIBUCIONES.md](data/ATRIBUCIONES.md). Las figuras que muestran fotos de MANTA (`v7_portada.png` y `e13_perdidas_*.png`) quedan bajo CC BY-NC-SA 4.0, sin uso comercial. El paper, el código y la licencia de cada método y dataset están en [docs/creditos.md](docs/creditos.md). Para citar el repo, usa [CITATION.cff](CITATION.cff).
