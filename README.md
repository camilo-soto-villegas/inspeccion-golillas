# Inspección de golillas: qué herramienta usar según las piezas malas que tengas

![Una golilla buena y una mala de MANTA y, al lado, las 149 malas que hacen falta para certificar un inspector](docs/figuras/v7_portada.png)

Las plantas retiran las golillas defectuosas de una cinta transportadora con una cámara y un soplo de aire. Este repo probó **8 inspectores, 2 de visión clásica y 6 de IA de 2020 a 2025**, con criterios de la industria. **Ninguno se puede certificar con datos públicos.** Para demostrar que un inspector pierde menos del 2 % de las malas hacen falta 149 malas de un tipo de golilla, sin perder ninguna, y el set público que más trae tiene 74.

Con eso, el resultado de la v7 es una **guía para cualquier planta: según los datos de piezas malas que tengas, qué herramienta usar y qué te puede demostrar.** Cada herramienta se probó con las dos golillas de MANTA (CVPR 2025).

## 1. El hallazgo: 8 métodos y ninguno certificable

![e13: malas detectadas, buenas retiradas y tiempo por pieza de cada método](docs/figuras/e13_estado_del_arte.png)

| Método | Familia | Golilla roja: malas detectadas · buenas retiradas | Golilla amarillo-verde: malas · buenas retiradas | ms por pieza en CPU | Clase AIAG |
|---|---|---|---|---|---|
| Clásica (4 rasgos de forma) | Clásica | 36/74 · 4/148 | 26/72 · 4/144 | **13** | ❌ inaceptable |
| Clásica (6 rasgos, con tamaño) | Clásica | 37/74 · 4/148 | 27/72 · 4/144 | **13** | ❌ inaceptable |
| PatchCore propio | IA sin entrenamiento | 54/74 · 5/148 | 44/72 · 4/144 | 248 | ❌ inaceptable |
| PatchCore (anomalib) | IA sin entrenamiento | 63/74 · 6/148 | 43/72 · 6/144 | 2.899 | ❌ inaceptable |
| PaDiM | IA sin entrenamiento | 47/74 · 5/148 | 31/72 · 5/144 | 192 | ❌ inaceptable |
| AnomalyDINO | IA sin entrenamiento | error de memoria de la GPU del servidor | ídem | — | ❌ no cumple |
| Dinomaly | IA con entrenamiento | **70/74** · 5/148 | **54/72** · 4/144 | 4.441 | ❌ inaceptable |
| WinCLIP | IA con texto | 52/74 · 3/148 | 49/72 · 10/144 | 10.996 | ❌ inaceptable |

1. **Ninguno cumple el criterio «aceptable» del AIAG.** Hacía falta detectar 73 de 74 y 71 de 72 malas, retirar 7 buenas o menos y tardar 100 ms o menos por pieza.
2. **La clásica es la única que cabe en el tiempo (13 ms), pero no ve la superficie.** Mide la forma, y la mayoría de los defectos de MANTA son rayas, manchas y grietas.
3. **La IA ve la superficie, pero no llega al 98 %.** Ordena muy bien las piezas (AUC de hasta 0,995), pero con el umbral calibrado la mejor, Dinomaly, detecta 70/74 y 54/72. Juntando los 7 métodos que corrieron, cada uno con su mejor umbral, se llega a 71/74 y 62/72.
4. **Aunque uno cumpliera, no quedaría certificado.** Con 74 malas no se puede demostrar el 2 %. La mejor, Dinomaly en la roja, pierde 4 de 74, y con 95 % de confianza su no detección real puede llegar al 13,3 %.

**Cómo se probó:** los requisitos salen de normas (AIAG MSA, VDI/VDE/VDMA 2632-3 e ISO/IEC TS 4213), no del autor ([docs/valores.md](docs/valores.md)). El umbral es conformal, calculado solo con buenas. La prueba quedó sellada con la huella SHA-256 de cada imagen antes de abrirla, y la corrida que decide se hizo una sola vez. Detalle en el [ADR 0017](docs/adr/0017-n0-v2-estado-del-arte.md).

## 2. La guía: qué datos tienes, qué herramienta usas

```mermaid
flowchart TD
    Q["¿Qué datos de piezas malas tienes?"] --> S1{"¿149 malas o más de un tipo,<br/>nunca vistas por el inspector?"}
    S1 -->|sí| T1["S1 · Cuenta de cero fallas<br/>y Clopper-Pearson"]
    S1 -->|no| S2{"¿60 malas o más,<br/>con el tamaño de cada defecto?"}
    S2 -->|sí| T2["S2 · Curva POD<br/>(MIL-HDBK-1823A)"]
    S2 -->|no| S3{"¿Algunas malas,<br/>repartidas en varios sets o tipos?"}
    S3 -->|sí| T3["S3 · Modelo jerárquico<br/>con assurance"]
    S3 -->|no, solo buenas| T4["S4 · Umbral conformal<br/>y falso rechazo"]
    T2 & T3 & T4 --> T5["S5 · Piloto en la línea<br/>con prueba secuencial (SPRT)"]
```

| Situación | Herramienta | Qué demuestra | Qué mostró en MANTA |
|---|---|---|---|
| **S1** · 149 malas o más de un tipo, nunca vistas | Cuenta de cero fallas e intervalo de Clopper-Pearson | Que el inspector pierde menos del 2 % de las malas, con 95 % de confianza | No se puede aplicar: MANTA trae 74 y 72 |
| **S2** · 60 malas o más con el tamaño de cada defecto (40 si el inspector da un puntaje) | Curva POD | Desde qué tamaño detecta el 90 % con 95 % de confianza (a90/95), y dónde poner el umbral | Ningún método asegura el 90 % para un defecto de tamaño común |
| **S3** · Pocas malas, repartidas en varios sets o tipos | Modelo bayesiano jerárquico con assurance | Qué no detección esperar en un tipo nuevo y cuántas malas pediría su piloto | Ningún método llega al 50 % de assurance: primero hay que mejorar el detector |
| **S4** · Solo buenas | Umbral conformal y falso rechazo | Cuántas buenas bota, con confianza. La detección no: sin malas no se puede | Protocolo fijado; espera a los finalistas de la v6 |
| **S5** · La línea ya funciona y se juntan malas en producción | Prueba secuencial de Wald (SPRT) | Aceptar o rechazar con menos malas que una prueba de tamaño fijo | Rechaza 13 de 14 inspectores entre la mala 9 y la 54 |

S5 sirve después de cualquiera de las otras: es cómo se junta, en la planta, la evidencia que falta. La guía y su pre-registro están en el [ADR 0023](docs/adr/0023-v7-preregistro-guia-por-datos.md).

## 3. Lo que mostró cada herramienta en MANTA

### S1 · Cuenta de cero fallas
Con 149 malas de un tipo y ninguna perdida, la no detección queda bajo el 2 % con 95 % de confianza, porque (1 − 0,02)^149 ≤ 0,05. Es la vara de las demás. Ningún set público de golillas la alcanza, ni sumando las dos de MANTA (146), que además son tipos distintos ([ADR 0021](docs/adr/0021-v6-datos-sin-fotos-propias.md)). La figura de arriba muestra la cuenta.

### S2 · Curva POD: desde qué tamaño detecta el inspector
La curva POD (del MIL-HDBK-1823A) dice qué probabilidad tiene el inspector de detectar un defecto según su tamaño. El tamaño sale de la máscara que los autores de MANTA dibujaron sobre cada mala.

![Curva POD de cada método en las dos golillas de MANTA](docs/figuras/v7_c1_pod.png)

1. **Ningún método asegura el 90 % para un defecto de tamaño común.** Solo 4 de las 14 curvas (7 métodos × 2 golillas) llegan a un a90/95 dentro de los tamaños medidos. La mejor es Dinomaly en la amarillo-verde: asegura los defectos desde 3.142 px, y solo 18 de 72 malas tienen uno así de grande. La mitad de los defectos mide menos de 1.014 px en la roja y de 1.234 px en la amarillo-verde.
2. **Las 14 curvas mezclan tipos de defecto.** Con el mismo tamaño, una raya y un fragmento no se detectan igual: en la amarillo-verde, Dinomaly detecta 1 de 12 rayas, cuando su tamaño hacía esperar 6. Una planta necesitaría una curva por tipo de defecto, con unas 60 malas de cada tipo.
3. **La clásica mira solo una de las 5 vistas.** Cerca de la mitad de las malas que pierde tienen el defecto en otra vista.

![Falso positivo contra a90/95 al mover el umbral](docs/figuras/v7_c3_umbral.png)

4. **Mover el umbral no lo arregla.** Con hasta un 5 % de buenas retiradas, lo mejor es Dinomaly: asegura 24 de 74 malas en la roja y 21 de 72 en la amarillo-verde.
5. **Asegurar la mitad de los defectos cuesta caro.** Con las IA que llegan, hay que retirar entre el 5 % y el 37 % de las buenas. Con la clásica roja, el 84 % y el 97 %. 7 de las 14 curvas no llegan nunca.
6. **a90/95 no se mira solo.** Puede mejorar con un umbral más estricto que detecta menos malas, porque el análisis premia perder solo las chicas. Siempre va junto a la tasa de detección.

Resultados: `resultados/v7_c1_pod.csv`, `v7_c3_umbral.csv` y `v7_c3_resumen.csv`.

### S3 · Modelo jerárquico: ¿sirve lo que se vio en otros sets?
Junta cómo le fue a cada método en 5 sets de golillas (las 2 de MANTA, saksit, Edge Impulse y Washer Classifier) y estima cómo le iría con un tipo nuevo. La «assurance» es la probabilidad de que un piloto con n malas termine demostrando el 2 %.

![Modelo jerárquico: pérdidas por set, tipo nuevo y assurance](docs/figuras/v7_c2b_jerarquico.png)

1. **Ningún método llega al 50 % de assurance, ni con 500 malas en el piloto.** El mejor es PatchCore: el 16 % de los pilotos saldría bien.
2. **Un mismo método cambia mucho de un set a otro.** PatchCore pierde el 0 % de las malas en saksit y cerca del 50 % en Edge Impulse. Por eso la probabilidad de que un tipo nuevo quede bajo el 2 % va de 0,01 a 0,18 según el método.
3. **Lectura para una planta:** con estos detectores no se puede pedir prestada evidencia de otros sets. No conviene gastar en un piloto antes de mejorar el detector.

Resultados: `resultados/v7_c2b_metodos.csv`, `v7_c2b_sets.csv` y `v7_c2b_assurance.csv`.

### S4 · Solo buenas: el falso rechazo
Sin malas no se puede medir la detección, pero sí cuántas buenas bota el inspector. En MANTA, con las 148 y 144 buenas de prueba, la cota alta del falso positivo con el umbral de e13 va del 5,8 % al 12,4 %: con tan pocas buenas no hay certeza de cumplir el 5 % del AIAG. Para eso están las buenas nuevas de la MANTA completa, nunca vistas: con 1.498 en la roja, un inspector demuestra un falso rechazo de 5 % o menos si retira 58 o menos. Ese protocolo (D3 del [ADR 0021](docs/adr/0021-v6-datos-sin-fotos-propias.md)) quedó fijado antes de abrir esas fotos, y se corre cuando la v6 tenga finalistas.

### S5 · Piloto secuencial: cuántas malas revisar antes de decidir
En el piloto, las malas se revisan de a una y se decide apenas la evidencia alcanza. El plan acepta un inspector que pierde el 2 % y rechaza uno que pierde el 5 % (los límites «aceptable» y «marginal» del AIAG).

![Prueba secuencial de Wald: el plan y la repetición sobre MANTA](docs/figuras/v7_c2a_sprt.png)

1. **Descarta rápido un inspector malo.** Repetido sobre MANTA, rechaza 13 de los 14 inspectores (7 métodos × 2 golillas) entre la mala 9 y la 54. e13 necesitó las 74 o 72 para llegar a lo mismo. Dinomaly en la roja queda sin decisión.
2. **Aceptar uno bueno pide más malas:** 95 como mínimo, sin perder ninguna, y 209 en promedio si pierde justo el 2 %. Una prueba de tamaño fijo con los mismos riesgos pide 386.

Resultados: `resultados/v7_c2a_plan.csv` y `v7_c2a_manta.csv`.

## 4. Qué le diría a un fabricante

1. **Primero, mejora el detector.** Con los métodos probados, ningún piloto tiene buenas chances de salir bien: ninguno llega al 50 % de assurance (S3). Medir antes de eso gasta piezas malas, que son las escasas.
2. **Cuántas piezas necesitas,** según lo que quieras demostrar:

   | Quieres demostrar | Piezas | De dónde sale |
   |---|---|---|
   | Que pierde menos del 2 % de las malas | 149 malas de un tipo, sin perder ninguna | Cuenta de cero fallas ([ADR 0017](docs/adr/0017-n0-v2-estado-del-arte.md)) |
   | Desde qué tamaño detecta el 90 % | 60 malas con su tamaño, de cada tipo de defecto (40 si el inspector da un puntaje), y 3 veces más buenas | MIL-HDBK-1823A, 4.5.2.2 ([ADR 0022](docs/adr/0022-v7-certificar-con-pocas-malas.md)) |
   | Que bota 5 % de las buenas o menos | 1.498 buenas nunca vistas, retirando 58 o menos | Clopper-Pearson (D3 del [ADR 0021](docs/adr/0021-v6-datos-sin-fotos-propias.md)) |
   | Aceptar o rechazar en un piloto | Rechazar uno malo: de 9 a 54 malas en MANTA. Aceptar uno bueno: 95 malas o más, 209 en promedio, tope de 386 | SPRT de Wald ([ADR 0023](docs/adr/0023-v7-preregistro-guia-por-datos.md)) |

3. **Qué umbral usar.** Uno conformal, calculado solo con buenas, que es lo que una planta tiene en abundancia. Unas 64 buenas bastan para que la IA ordene bien las piezas. Hay que recalibrarlo por tipo de golilla y probablemente por lote: en Edge Impulse, con el umbral de otro lote, PatchCore retiró de 10 a 20 de 88 buenas (e12). Si tienes malas con su tamaño, la curva de la figura de S2 dice cuántas buenas cuesta cada tamaño de defecto asegurado.
4. **Cuánto cuesta equivocarse.**
   - **Botar buenas:** asegurar la mitad de los defectos de MANTA cuesta retirar del 5 % al 37 % de las buenas con la IA. Con la clásica, del 84 % al 97 % en la roja, y en la amarillo-verde no se llega.
   - **Dejar pasar malas:** el mejor método de e13, en su mejor golilla, puede estar perdiendo hasta el 13,3 % de las malas, con 95 % de confianza.
   - **Equivocarse en el piloto:** con el corte a las 386 malas, el plan rechaza el 5,9 % de las veces a un inspector que pierde el 2 %, y acepta el 6,8 % de las veces a uno que pierde el 5 %. Los dos pasan el 5 % nominal.
   - **Exigir cero fallas:** a un inspector que pierde el 1 % lo aprueba solo el 22 % de las veces (0,99^149).

> **Hasta dónde llega este resultado.**
> - Las golillas de MANTA son **de plástico moldeado**, no de metal: el resultado se traslada solo a medias a golillas metálicas.
> - **MANTA tiene licencia CC BY-NC-SA 4.0:** sirve para este repo abierto, no para un cliente comercial. Para una planta haría falta un set nuevo de la golilla real.
> - **La cota a90/95 depende de un valor que el handbook no escribe.** El MIL-HDBK-1823A (apéndice G) arma la cota con el contorno de verosimilitud del 95 %, sin dar el valor crítico. Aquí se usó χ²₁(0,90) = 2,706, que cubrió el 94,7 % en 300 simulaciones. Con el contorno conjunto, más ancho, solo Dinomaly en la amarillo-verde queda dentro del rango (5.396 px). Fuente: ADR 0023, C1.
> - **El plan del piloto no deja los riesgos en 5 %.** Con los límites de Wald y el corte a las 386 malas salen 5,9 % y 6,8 %. Una planta tendría que ajustar los límites y volver a simular el plan antes de usarlo; aquí no se calculó cuánto. Fuente: ADR 0023, C2a.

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
   La primera línea es la cuenta de 149, y la segunda, la prueba fija de 386 malas y el piloto secuencial. El piloto sale con la aproximación de Wald (218 y 163); la simulación de S5, que corta a las 386, da 209 y 170.
5. Inspecciona una foto con el inspector clásico de la v1:
   ```bash
   python -m golillas data/real/malas/m01.jpg data/real/buenas/b01.jpg
   ```
   Verás algo así:
   ```text
   RETIRAR   data/real/malas/m01.jpg  (puntaje 72.0 / umbral 56.2, 32 ms)
             · contorno exterior irregular (deformada o con muesca) (fourier_ext: 7 desv.)
             · borde del agujero dañado o cortado (desv_int_p95: 4 desv.)
   APROBADA  data/real/buenas/b01.jpg  (puntaje 5.0 / umbral 56.2, 30 ms)
   ```
6. Corre las pruebas automáticas: `pytest`.

## Glosario corto
- **Golilla**: arandela plana, un anillo con un agujero.
- **Inspector**: el sistema (cámara y programa) que decide si una pieza sigue o se retira.
- **Certificar**: demostrar con datos, y con una confianza dada, que el inspector cumple un criterio.
- **AIAG MSA**: manual de la industria automotriz para evaluar sistemas de medición. Su criterio «aceptable» pide no dejar pasar más del 2 % de las malas ni retirar más del 5 % de las buenas.
- **Clopper-Pearson**: intervalo de confianza exacto para una tasa, como la de malas perdidas.
- **Curva POD**: probabilidad de detectar un defecto según su tamaño. **a90/95** es el tamaño desde el que detecta el 90 %, con 95 % de confianza.
- **SPRT**: prueba secuencial de Wald. Revisa las piezas de a una y para apenas puede decidir.
- **Assurance**: la probabilidad de que un piloto termine demostrando lo que se busca.
- **Umbral conformal**: un umbral calculado con buenas que garantiza, en promedio, la tasa de falsas alarmas que se pide (aquí, 3 %).
- **AUC**: qué tan bien ordena un método las piezas, de malas a buenas; 1 es perfecto y 0,5 es azar.
- **ADR**: nota corta que registra una decisión, sus opciones y su evidencia.

El glosario completo está en [docs/glosario.md](docs/glosario.md).

## El camino, de la v1 a la v7
Cada versión destapó un límite y llevó a la siguiente.

| Versión | Qué se hizo | Qué destapó |
|---|---|---|
| **v1** | Rehacer en Python un inspector MATLAB, con 21 fotos propias | Funciona en su montaje (6/6 malas), pero no se traslada a fotos ajenas |
| **v2** | Clásica contra redes neuronales, y una prueba ciega con 191 fotos de Edge Impulse | La clásica detecta el 31 % de las malas ajenas; PatchCore, el 67 % |
| **v3 y v4** | Varios montajes y el umbral conformal | Con 15 buenas propias no se calibra ese umbral |
| **v5** | Estado del arte en MANTA (e13): 8 métodos, prueba sellada y corrida única | Ninguno cumple el AIAG |
| **v6** | Un embudo para elegir sin gastar datos, y la búsqueda de un set con 149 malas | No existe ese set |
| **v7** | La guía por situación de datos (S1 a S5), probada con MANTA | Primero hay que mejorar el detector |

![Fotos reales juzgadas por el inspector de la v1](docs/figuras/portada.png)

![La línea simulada: la cámara marca la golilla mala y el soplador la retira](docs/figuras/e07_linea.gif)

### Lo que logró la v1, con 21 fotos propias
| | Resultado |
|---|---|
| Golillas malas reales detectadas (cada foto probada sin haberla visto al calibrar) | **6 de 6** |
| Golillas buenas reales retiradas por error | **0 de 15** |
| Las mismas fotos giradas y en espejo | **42/42 malas y 0/105 buenas retiradas** |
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

- **v6, elegir sin gastar datos.** Un embudo que descarta lo imposible antes de la prueba final: requisitos del cliente, licencias, cotas baratas de tiempo y memoria, mejor detección posible en datos de desarrollo y una prueba sellada con 1 a 3 finalistas ([ADR 0019](docs/adr/0019-v6-metodo-de-seleccion.md)). El [catastro](docs/estado-del-arte.md#8-lo-que-e13-no-compara-catastro-de-la-v6-por-familia-28-nov-2026) ya pasó por ese embudo los 33 modelos de anomalib 2.7.1. Para la prueba sellada nueva hacían falta 149 malas por tipo, y dos búsquedas no encontraron ningún set que las tenga ([ADR 0021](docs/adr/0021-v6-datos-sin-fotos-propias.md)).
- **v7, la guía.** Se buscaron herramientas que validen un inspector con menos malas, se eligieron tres (curva POD, SPRT y jerárquico con assurance) y se fijó cada análisis en un commit antes de correrlo ([ADR 0022](docs/adr/0022-v7-certificar-con-pocas-malas.md), [ADR 0023](docs/adr/0023-v7-preregistro-guia-por-datos.md)).

El árbol completo de decisiones está en [docs/arbol.md](docs/arbol.md).

---

## Detalle técnico

### Estructura
```text
golillas/            el paquete: cadena clásica (preproceso … decision), inspector, linea (simulador),
                     conjuntos (cargadores), metodos/ (clásica, PatchCore propio y anomalib), sello
golillas/tipos/      el perfil de cada tipo de golilla (vista de arriba, polaridad, escala)
experimentos/        un script por decisión (e00–e13); cada uno escribe su CSV y su gráfico
scripts/             descarga y sello de datasets, embudo, galería y los análisis de la v7 (v7_*.py)
resultados/          CSV de cada experimento y decisiones.json (lo que ganó y con qué criterio)
docs/                ADR, árbol, estado del arte, valores, créditos y glosario; se abre en Obsidian
data/real/           21 fotos propias (15 buenas, 6 malas)
data/sellos/         huellas SHA-256 de las particiones de los datasets públicos (sin imágenes)
tests/               46 pruebas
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
