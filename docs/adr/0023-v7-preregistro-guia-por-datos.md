# ADR 0023 · v7: qué herramienta usar según los datos que hay, y el pre-registro de la rama C

**Estado:** aceptada al hacer este commit, que fija los análisis antes de correrlos (como D3 del [ADR 0021](0021-v6-datos-sin-fotos-propias.md)) · **Fecha:** 2026-11-29 · **Nivel:** N1 (método de la v7) · Viene del [ADR 0022](0022-v7-certificar-con-pocas-malas.md) · **Solo informa:** no cambia la corrida de e13 ni el criterio del [ADR 0017](0017-n0-v2-estado-del-arte.md)

> **Nota del 30 nov 2026 (#15):** el análisis se pre-registró, pero los datos de e13 ya eran conocidos cuando se fijó. Por eso la v7 es **exploratoria**, no una confirmación independiente. La confirmación con datos nuevos es la prueba de la tableta roja ([ADR 0024](0024-v8-demostrar-cumplimiento-y-alcance.md), sección 4).

## Contexto: el problema sirve más allá de las golillas
Las ramas A y B del ADR 0022 dejaron dos cosas claras. Primero, no hay un set público con 149 golillas malas de un tipo, y armar uno cuesta: hacen falta piezas malas de fábrica y alguien que las etiquete. Segundo, hay herramientas matemáticas que validan un inspector con menos datos, pero cada una sirve para una situación distinta.

El 29 nov 2026 Camilo propuso convertir eso en el producto de la v7: **una guía que un ingeniero pueda llevar a cualquier planta.** La idea es poder decir «revisé todo y no hay un dataset completo; con los datos que sí tienes, esta es la herramienta que sirve, y esto es lo que te puede demostrar». La misma guía sirve para otras piezas, no solo para golillas.

## La guía: qué datos tienes, qué herramienta usas y qué te demuestra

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

| Situación | Herramienta | Qué demuestra | Qué no demuestra | Dónde se prueba en este repo |
|---|---|---|---|---|
| **S1** · 149 malas o más de un tipo, nunca vistas | Cuenta de cero fallas e intervalo de Clopper-Pearson | Que el inspector pierde menos del 2 % de las malas, con 95 % de confianza (criterio «aceptable» del AIAG) | — | No hay set público. e13 ya calcula este intervalo; queda como la vara |
| **S2** · 60 malas o más (40 si el inspector da un puntaje), con el tamaño de cada defecto | **Curva POD** (probabilidad de detección según el tamaño) | Desde qué tamaño detecta el 90 % con 95 % de confianza (a90/95), y dónde poner el umbral | Una tasa de no detección para todas las malas juntas | **C1 y C3**, con las 74 y 72 malas de MANTA y sus máscaras |
| **S3** · Pocas malas, repartidas en varios sets o tipos parecidos | **Modelo bayesiano jerárquico** con «assurance» | Qué no detección esperar en un tipo nuevo y cuántas malas pediría su piloto | Nada, si los sets son muy distintos entre sí (el modelo lo muestra) | **C2b**, con MANTA (2 tipos), saksit, Edge Impulse y Washer Classifier |
| **S4** · Solo buenas | Umbral conformal y medición del falso rechazo | Cuántas buenas bota, con confianza | La detección: sin malas no se puede | **D3** del [ADR 0021](0021-v6-datos-sin-fotos-propias.md), con las 1.498 y 1.488 buenas nuevas de MANTA |
| **S5** · La línea ya funciona y se pueden juntar malas en producción | **Prueba secuencial de Wald (SPRT)** | Aceptar o rechazar con menos malas que una prueba de tamaño fijo con los mismos riesgos | Nada con menos de 95 malas sin pérdidas, si se exige 2 % | **C2a**, cálculo y repetición sobre las malas de MANTA |

S5 sirve después de cualquiera de las otras: es cómo se junta, en la planta, la evidencia que falta.

## Reglas para toda la rama C
- **Solo informa.** Todos los datos ya se miraron en e13. Nada de esto cambia e13 ni el criterio del ADR 0017. Lo único que puede decidir es D3, que tiene su propio protocolo.
- **Datos:** `resultados/e13_metodos_puntajes.csv` (MANTA: 74 y 72 malas, 148 y 144 buenas), `resultados/e13_informa.csv` (los sets que solo informan) y las máscaras de MANTA Tiny (`ground_truth/<defecto>/<pieza>.png`, una por pieza mala, de 1.280 × 256 px: 5 vistas de 256 × 256). Las buenas nuevas de D3 no se tocan.
- **Métodos:** los 7 con puntajes en e13: `clasica_4`, `clasica_v3_6`, `patchcore_propio`, `patchcore`, `padim`, `dinomaly` y `winclip`. AnomalyDINO no tiene puntajes guardados.
- **Detectada = retirada.** Una mala cuenta como detectada si e13 la retiró (`retira = True`) con su umbral conformal. No se recalibra ningún umbral. Solo C3 recorre otros umbrales, y lo informa como curva.
- **Dónde corre:** en el Mac, en segundos, salvo leer el área de las máscaras, que están en norea (CPU, segundos). A este repo solo sube una tabla de áreas, sin imágenes.
- **Un commit por análisis,** y el resultado se publica salga como salga.

## C1 · Curva POD (situación S2)
1. **Tamaño de cada defecto (a).** Es el **área de la máscara en la vista donde es más grande**, en píxeles de la imagen de 256 × 256. Se elige esta medida porque el puntaje de la pieza en la IA es el máximo de sus 5 vistas: el defecto se juzga donde más se ve. Se usa área y no largo porque las malas de MANTA son sobre todo fragmentos y manchas, no grietas. Como lectura secundaria se informa también el área total en las 5 vistas, sin cambiar la principal. Una máscara vacía en las 5 vistas se saca y se cuenta (no se espera ninguna).
2. **Modelo.** Regresión logística de «detectada o no» sobre el logaritmo del área (enlace logit), por máxima verosimilitud, para cada método y cada tipo de golilla. Es el análisis «hit/miss» del MIL-HDBK-1823A, que dice que el logit suele ser el mejor enlace (apéndice G). Se informan a50, a90 y a90/95.
3. **Cota del 95 %:** con el método de razón de verosimilitud, que el handbook prefiere para hit/miss porque da cotas más cercanas a su confianza nominal que el método de Wald.
4. **Diagnósticos, para el criterio 6:**
   - **Área contra log(área):** se ajusta también sobre el área sin logaritmo y se informa la diferencia de deviance. No cambia la lectura principal.
   - **Mezcla de tipos de defecto:** una prueba de razón de verosimilitud agrega el grupo de defecto como factor (`fragmentation`, `stain`, `scratch`, `multi_anomalies` y «otros», que junta los tipos con menos de 9 malas). Si p < 0,05, la curva se informa como «mezcla de tipos de defecto», con una advertencia.
   - **Sin relación con el tamaño:** si la pendiente no es positiva con p < 0,05, el método no detecta mejor los defectos grandes. Entonces no hay curva POD, y eso se informa como resultado.
   - **Sin ajuste posible:** si el método detecta todas o ninguna, o si los datos se separan por completo, se informa así.
5. **Lectura.** Si a90/95 queda sobre el defecto más grande observado, se informa «no alcanza el 90 % en el rango medido». Se compara a90/95 con la distribución de áreas de las malas de MANTA, para decir qué fracción de los defectos queda bajo el tamaño que el inspector asegura.

**Qué se espera, escrito antes de correr.** Según la galería del P3, las malas que todos pierden son abolladuras de poco relieve y rayas finas. Si son de área chica, la pendiente debería ser positiva en los métodos de IA y a90/95 debería quedar en la cola alta de los defectos. En la clásica, que detecta 26 a 37 malas por tipo, se espera una relación débil con el tamaño. Si las perdidas no son las más chicas, la pendiente sale plana y la curva POD no sirve para este inspector. Eso también responde la pregunta de la guía, porque dice que su falla no depende del tamaño.

### C1 · Precisiones del 29 nov 2026, anotadas antes de correr la regresión
Se escribieron después de leer las máscaras y antes de cruzar las áreas con las detecciones. Ninguna cambia lo que pide el pre-registro; dicen cómo se hace lo que el texto no dejaba fijo.
1. **Las máscaras no son binarias.** Traen bordes suavizados, con niveles de gris de 1 a 254 (probablemente por la reducción a 256 px). Un píxel cuenta como defecto si vale **128 o más**, la mitad de 255. Contar todo lo que no es cero inflaría el área en un 11 % (mediana). Con el umbral de 128, el área queda a menos de 3 % del área «suave» (suma de grises / 255) en las 146 máscaras. Ninguna máscara queda vacía, y las 146 piezas y sus defectos calzan con las malas de e13.
2. **Valor crítico de la cota.** El handbook (apéndice G, pp. 132–134) arma la cota como la envolvente de las curvas cuyos parámetros quedan dentro del contorno de verosimilitud del 95 %, pero no escribe el valor crítico. Se usa el **perfil de verosimilitud de log(a90) con χ²₁(0,90) = 2,706**, la cota unilateral del 95 % de una sola cantidad. Como sensibilidad se informa el contorno conjunto de los dos parámetros, χ²₂(0,95) = 5,991, que es más ancho. En 300 sets simulados de 74 malas con una curva conocida, la primera cubre el a90 verdadero el 94,7 % de las veces y la segunda el 99,0 % (`tests/test_v7_c1_pod.py` prueba el ajuste y la cota). Si la cota no cierra por arriba, a90/95 es infinito: pasa cuando la prueba de pendiente da menos de 2,706.
3. **Prueba de pendiente:** razón de verosimilitud contra el modelo sin tamaño, bilateral. Hay curva solo si b1 > 0 y p < 0,05.
4. **Separación en la prueba de mezcla:** si un grupo de defecto queda todo detectado o todo perdido, su coeficiente se va al infinito. La prueba usa entonces el supremo de la verosimilitud, que es finito, y el grupo se marca.
5. **Exploratorio, fuera del pre-registro:** la clásica mira solo la vista 0 (`golillas/tipos/manta_*.json`). Se cuenta cuántas malas tienen el defecto fuera de esa vista y cuántas de ellas detecta, porque eso cambia cómo se lee su curva.
6. **Dónde corrió:** la copia del repo en norea no es un clon de git, así que los scripts se copiaron a mano en vez de hacer `git pull`. El código del cargador y los sellos de prueba tienen la misma huella SHA-256 en las dos máquinas.

Scripts: `scripts/v7_c1_areas.py` (norea, 0,7 s, 50 MB) y `scripts/v7_c1_pod.py` (Mac, segundos). Tabla: `resultados/v7_c1_areas.csv`.

### C1 · Resultado (29 nov 2026, corrido una vez después de fijar las precisiones)
**Con el umbral de e13, ningún método asegura el 90 % de detección para un defecto de tamaño común.** Solo 4 de las 14 curvas llegan a un a90/95 dentro de los tamaños medidos. La mejor es Dinomaly en la amarillo-verde: detecta al menos el 90 % de los defectos desde **3.142 px** (5 % de una vista), con 95 % de confianza, y solo el 25 % de las malas tiene un defecto así de grande. Además, **las 14 curvas mezclan tipos de defecto**: con el mismo tamaño, una raya y un fragmento no se detectan igual. Por eso una sola curva por tamaño no describe bien a ningún método.

![Curva POD de cada método en las dos golillas de MANTA](../figuras/v7_c1_pod.png)

| Método | Roja: detecta | Roja: a90/95 | Amarillo-verde: detecta | Amarillo-verde: a90/95 |
|---|---|---|---|---|
| `clasica_4` | 36/74 | no llega (12.100 px) | 26/72 | no llega (42.896 px) |
| `clasica_v3_6` | 37/74 | no llega (10.617 px) | 27/72 | no llega (39.248 px) |
| `patchcore_propio` | 54/74 | no llega (17.065 px) | 44/72 | no llega (346.382 px) |
| `patchcore` | 63/74 | **4.279 px**, asegura 1 de 74 | 43/72 | **30.246 px**, asegura 3 de 72 |
| `padim` | 47/74 | no llega (138.729 px) | 31/72 | no llega (18,9 millones de px) |
| `dinomaly` | 70/74 | **sin curva POD** (pendiente p = 0,082) | 54/72 | **3.142 px**, asegura 18 de 72 |
| `winclip` | 52/74 | no llega (196.264 px) | 49/72 | **18.313 px**, asegura 3 de 72 |

«No llega» quiere decir que a90/95 queda sobre el defecto más grande medido: 4.729 px en la roja y 35.747 px en la amarillo-verde. La mitad de los defectos mide menos de 1.014 px en la roja y de 1.234 px en la amarillo-verde. Un número sobre 65.536 px pasa de una vista entera y solo dice que la curva no se acerca al 90 %. Todo está en `resultados/v7_c1_pod.csv`, con a50, a90, las pendientes y cada prueba.

**Los diagnósticos que pide el criterio 6:**
- **Pendiente.** Es positiva y significativa en 13 de 14 curvas: los defectos grandes se detectan más. La excepción es Dinomaly en la roja, que pierde solo 4 malas y da p = 0,082 con la prueba bilateral fijada en la precisión 3. Con una prueba de un solo lado habría dado 0,041; se informa como «sin curva POD», tal como quedó escrito antes de correr.
- **Mezcla de tipos de defecto.** La prueba da p < 0,05 en las 14 curvas, de p < 0,0001 a p = 0,022, así que todas llevan la advertencia. El caso más claro son las **rayas de la amarillo-verde**: por su tamaño se esperaba que Dinomaly detectara 6 de 12 y detecta 1, y PatchCore detecta 0 de 12, cuando se esperaban 4,5. Los fragmentos, en cambio, se detectan un poco más de lo que predice su tamaño. En la roja, el grupo «otros» (abolladuras, contaminación y protuberancias, 5 malas) se pierde más de lo esperado. Es lo mismo que mostró la galería del P3.
- **Área contra log(área).** El logaritmo ajusta igual o mejor. En la amarillo-verde, la deviance baja entre 7 y 25 puntos. En la roja, la diferencia va de −0,8 a 3,7 puntos, sin un ganador claro.
- **Separación.** El tamaño no separa por completo las detectadas de las perdidas en ninguna curva, y ningún método detecta todas o ninguna. En la prueba de mezcla, algunos grupos quedan todos detectados o todos perdidos (columna `grupos_separados`).
- **Sensibilidad de la cota.** Con el contorno conjunto, χ²₂(0,95), solo Dinomaly en la amarillo-verde sigue dentro del rango: 5.396 px, que asegura el 11 % de las malas.
- **Lectura secundaria, con el área total de las 5 vistas.** En la roja ningún método llega al 90 %. En la amarillo-verde llegan Dinomaly (asegura el 8 %) y las dos clásicas (4 %).

**Lo que no se esperaba.** El pre-registro esperaba una relación débil entre la clásica y el tamaño. Salió lo contrario: la clásica tiene las pendientes más fuertes (b1 ≈ 1,4–1,5, p < 0,00001). La parte exploratoria explica una parte: **la clásica mira solo la vista 0, y 21 de 74 malas de la roja y 20 de 72 de la amarillo-verde tienen el defecto en otras vistas.** De esas detecta 2 y 0. Así, cerca de la mitad de lo que pierde son defectos que no puede ver (`resultados/v7_c1_clasica_vista0.csv`). Dentro de la vista 0 detecta 34 de 53 y 26 de 52. Además, Dinomaly y WinCLIP pierden la mala más grande de la amarillo-verde, una compresión de 35.747 px: un defecto grande que no se ve.

**Qué le dice esto a la guía (situación S2).** La curva POD sí se puede aplicar con 74 y 72 malas que tienen máscara: el handbook pide 60. Pero en MANTA responde «ningún método asegura los defectos de tamaño común». Y como el tamaño no explica solo qué se detecta, una planta necesitaría **una curva por tipo de defecto**, con unas 60 malas de cada tipo. Para la guía, eso significa que **S2 sirve cuando los defectos son de un solo mecanismo**, como las grietas para las que se escribió el handbook. Con defectos mezclados, primero hay que separarlos por tipo, y se vuelve a la falta de datos de S1.

## C3 · Umbral desde la curva POD (situación S2)
Para cada método y tipo, se recorren como umbrales todos los puntajes observados en la prueba. En cada umbral se calcula el falso positivo con las 148 y 144 buenas de prueba (con su cota de Clopper-Pearson) y el a90/95 con el modelo de C1. El resultado es una curva de falso positivo contra a90/95, la que el MIL-HDBK-1823A usa para mover el umbral. En la curva se marcan dos puntos: el umbral conformal de e13 y el umbral más alto cuyo falso positivo observado no pasa del 5 %. **No se elige un umbral nuevo:** las buenas de prueba ya se miraron y la curva solo muestra el intercambio.

**Qué se espera.** Bajar el umbral mejora a90/95 a costa de más falsos positivos. El umbral de e13 debería quedar cerca del punto del 5 %, porque fue calibrado para un 3 %.

### C3 · Precisiones del 29 nov 2026, anotadas antes de correr
1. **El punto del 5 %.** Tomado al pie de la letra, «el umbral más alto cuyo falso positivo no pasa del 5 %» sería siempre el puntaje más alto, con 0 falsas. Se usa lo que el texto quiso decir: el umbral **más permisivo** con a lo más el 5 % de buenas retiradas (⌊0,05 · buenas⌋ = 7 falsas), el mismo punto que `punto_roc` del [ADR 0019](0019-v6-metodo-de-seleccion.md).
2. **Regla de retiro:** se retira si el puntaje supera el umbral, como en e13. Un puntaje infinito (la clásica no midió la pieza) se retira siempre. Se recorren los puntajes finitos observados, más esos dos umbrales.
3. **Cota del falso positivo:** intervalo exacto de Clopper-Pearson del 95 %, el mismo de `golillas.decision.ic_exacto`.
4. **a90/95 en cada umbral:** con la función de C1 sin cambios. Si en ese umbral no hay curva (detecta todas, el tamaño separa por completo o la pendiente no pasa la prueba), se anota el estado y no hay a90/95.
5. **Lecturas que no estaban escritas,** solo para describir la curva y no para elegir un umbral: el menor falso positivo con el que a90/95 entra en el rango medido, y el menor con el que llega a la mediana de los defectos (asegura la mitad de las malas).
6. **Dónde corre:** en norea (CPU, unos 1.000 ajustes), con `scripts/v7_c3_umbral.py`.

### C3 · Resultado (29 nov 2026, 37 s en norea)
**Mover el umbral no arregla lo que mostró C1.** Con hasta un 5 % de buenas retiradas (7 falsas o menos), el mejor a90/95 es el de Dinomaly: 1.389 px en la roja, que asegura 24 de 74 malas, y 2.669 px en la amarillo-verde, que asegura 21 de 72. Los dos salen con un umbral **más estricto** que el de e13 (3 y 0 falsas, y menos malas detectadas). Para asegurar la mitad de los defectos (a90/95 bajo la mediana) habría que retirar entre el 5 % y el 97 % de las buenas, según el método. En 7 de las 14 curvas no se llega nunca, por una de dos razones: el método ya detecta todas las malas antes de llegar, y entonces la curva POD deja de existir; o la curva no baja tanto (las clásicas y PaDiM en la amarillo-verde).

![Falso positivo contra a90/95 al mover el umbral](../figuras/v7_c3_umbral.png)

| | Umbral de e13 | Punto del 5 % (7 falsas) | Falsas para asegurar la mitad de los defectos |
|---|---|---|---|
| Roja | Retira de 3 a 6 de 148 buenas | Solo PatchCore entra en el rango: 2.849 px, asegura 4 de 74 | Dinomaly: 8 falsas (5,4 %), pero con solo 3 malas perdidas. Las clásicas: 125 y 143 (84 % y 97 %). Los demás no llegan |
| Amarillo-verde | Retira de 4 a 6 de 144; WinCLIP, 10 (6,9 %) | Entran 5 métodos. El mejor es Dinomaly: 3.199 px, asegura 17 de 72 | Dinomaly: 15 falsas (10,4 %). PatchCore propio: 25 (17 %). WinCLIP: 30 (21 %). PatchCore: 53 (37 %). Las clásicas y PaDiM no llegan |

Cada umbral está en `resultados/v7_c3_umbral.csv`, con el intervalo de Clopper-Pearson del falso positivo; el resumen, en `resultados/v7_c3_resumen.csv`. Con 148 y 144 buenas, la cota alta del 95 % en el umbral de e13 va de 5,8 % a 12,4 %, así que tampoco hay certeza de cumplir el 5 % del AIAG.

**Contra lo esperado.** Se esperaba que bajar el umbral mejorara a90/95 a costa de más falsos positivos. En general pasa, pero **no de forma pareja**: a90/95 a veces mejora al **subir** el umbral. Pasa porque el análisis hit/miss premia que las perdidas sean las chicas. Si un umbral más estricto pierde unos defectos chicos más, la curva se empina y a90/95 baja, aunque el método detecte menos. Es lo que les pasa a los dos mejores puntos de Dinomaly. Lo contrario se ve en la clásica roja y en PatchCore amarillo-verde entre 15 % y 25 %: al detectar defectos chicos nuevos, la curva se aplana y a90/95 sube. También se esperaba que el umbral de e13 quedara cerca del punto del 5 %, y así fue: es un poco más estricto en 13 de 14 curvas (3 a 6 falsas contra 7). La excepción es WinCLIP amarillo-verde, que con las buenas de prueba retira 10.

**Qué le dice esto a la guía.** La curva de intercambio es útil para una planta: dice cuánto cuesta en buenas botadas cada tamaño de defecto asegurado. En MANTA dice que asegurar defectos de tamaño común cuesta entre el 5 % y el 37 % de las buenas con las IA que llegan, y que con la clásica habría que botar casi todas las buenas o no se llega. Trae dos advertencias. **a90/95 no se puede mirar solo**, porque puede mejorar detectando menos; siempre va junto a la tasa de detección. Y, como en C1, las curvas mezclan tipos de defecto, así que los números valen para la mezcla de MANTA y no para cada tipo.

## C2a · Prueba secuencial (situación S5)
1. **Plan:** p0 = 2 % y p1 = 5 % de no detección (límites «aceptable» y «marginal» del AIAG), con α = β = 5 %. Se calculan los límites de Wald, la curva de operación (probabilidad de aceptar según la no detección real) y el número promedio de malas, entre 0 y 10 %. Para revisar las aproximaciones de Wald se usan 100.000 pilotos simulados con semilla 0. Si no hay decisión a las 386 malas (el tamaño de la prueba fija con los mismos riesgos), se decide con la prueba fija.
2. **Repetición sobre MANTA:** para cada método y tipo, las malas se ordenan por nombre de pieza, de menor a mayor, y se pasan una a una por el SPRT. Se informa la decisión y en qué mala se tomó, o «sin decisión» si se acaban las malas.

**Precisiones del 29 nov 2026, anotadas antes de correr.**
1. **Grilla:** no detección de 0 a 10 % cada 0,5 % (21 valores), con 100.000 pilotos simulados en cada uno, todos con un mismo generador de semilla 0, en ese orden.
2. **Corte a las 386 malas:** si no hay decisión, decide la prueba fija de `scripts/v7_tamanos_muestra.py`, que acepta con 12 perdidas o menos. El promedio de malas simulado incluye ese corte.
3. **Aproximaciones de Wald:** la curva de operación sale de la ecuación en h, p (p1/p0)^h + (1 − p) ((1 − p1)/(1 − p0))^h = 1, y el número promedio de malas sale de la identidad de Wald. Las dos ignoran el exceso sobre los límites, y la simulación dice cuánto pesa eso.
4. **Dónde corre:** en norea (CPU), con `scripts/v7_c2a_sprt.py`.

**Qué se espera.** Con estos límites, **aceptar exige al menos 95 malas seguidas sin perder ninguna**, y MANTA tiene 74 y 72. Así que ningún método puede ser aceptado, solo rechazado. Rechazar exige 4 malas perdidas hasta la mala 27, 5 hasta la 57 y 6 hasta la 88 (límite de rechazo 3,108 + 0,0328 × n, con los valores de arriba). La clásica debería quedar rechazada en pocas malas. Dinomaly en la roja (4 perdidas de 74) puede terminar sin decisión.

### C2a · Resultado (29 nov 2026, 7,6 s en norea)

> **Rehecho el 30 nov 2026 en la v8 ([ADR 0024](0024-v8-demostrar-cumplimiento-y-alcance.md), [#3](https://github.com/camilo-soto-villegas/inspeccion-golillas/issues/3)).** Lo que sigue es el resultado con los límites de Wald, que se conserva como registro. Calculado de forma exacta, por programación dinámica, ese plan tiene riesgos reales de **5,81 % y 6,77 %** (la simulación daba 5,9 % y 6,8 %). `scripts/v7_c2a_sprt.py` ahora usa los límites calibrados, a = 4,334 y b = −4,494, con los que α y β exactos quedan ≤ 5 %. Revisa en promedio **299 malas si el inspector pierde el 2 % y 237 si pierde el 5 %** (23 % y 39 % menos que la prueba fija de 386, no 46 % y 56 %), y **aceptar pide 145 malas sin pérdidas**, no 95. Sobre MANTA sigue rechazando 13 de 14 inspectores, ahora entre la mala 10 y la 65, y Dinomaly en la roja sigue sin decisión. Este plan demuestra no detección < 5 %, no < 2 %. Los CSV `v7_c2a_*` traen las dos versiones.
**El SPRT rechaza 13 de los 14 inspectores entre la mala 9 y la 54, y deja a Dinomaly roja sin decisión.** e13 necesitó las 74 o 72 malas para llamarlos «inaceptables». El piloto secuencial habría llegado a la misma respuesta revisando entre el 12 % y el 73 % de esas malas.

![Prueba secuencial de Wald: el plan y la repetición sobre MANTA](../figuras/v7_c2a_sprt.png)

**El plan, revisado con 100.000 pilotos por punto** (`resultados/v7_c2a_plan.csv`):
- **Las aproximaciones de Wald calzan en los extremos, pero el corte a las 386 malas pesa en el medio.** A un inspector con 2 % de no detección lo acepta el 94,1 % de las veces, no el 95 %. A uno con 5 % lo acepta el 6,8 %, no el 5 %. **Los riesgos reales son 5,9 % y 6,8 %, sobre el 5 % nominal.** Pasa porque el 11,6 % de los pilotos con 2 % llega a la mala 386 sin decidir, y el 30 % si la no detección es 3 %. Ahí decide la prueba fija, que tiene sus propios errores.
- **Malas que revisa en promedio:** 209 si el inspector tiene 2 % y 170 si tiene 5 %. Contra 386 de la prueba fija, son 46 % y 56 % menos. El peor caso es una no detección de 3 %, justo entre los dos límites: 255 malas en promedio (Wald decía 305, porque ignora el corte). Un inspector perfecto se acepta en exactamente 95 malas.

**La repetición sobre MANTA** (`resultados/v7_c2a_manta.csv`), con las malas en orden de nombre:

| Método | Roja: decide en la mala | Amarillo-verde: decide en la mala |
|---|---|---|
| `clasica_4` | rechaza en la 22 | rechaza en la 13 |
| `clasica_v3_6` | rechaza en la 31 | rechaza en la 23 |
| `patchcore_propio` | rechaza en la 32 | rechaza en la 16 |
| `patchcore` | rechaza en la 54 | rechaza en la 10 |
| `padim` | rechaza en la 31 | rechaza en la 9 |
| `dinomaly` | **sin decisión** (4 perdidas de 74) | rechaza en la 37 |
| `winclip` | rechaza en la 32 | rechaza en la 16 |

Todos los rechazos llegan con 4 o 5 malas perdidas, justo donde los pone el límite. A Dinomaly roja le faltarían 143 malas más, seguidas y sin pérdidas, para ser aceptado.

**Contra lo esperado.** Se cumplió lo central: ningún método se puede aceptar con MANTA, y Dinomaly roja termina sin decisión. Se esperaba que la clásica fuera la más rápida en ser rechazada, y no lo fue. En la amarillo-verde, PaDiM (mala 9) y PatchCore (mala 10) se rechazan antes que la clásica (13 y 23). Depende de qué malas aparecen primero en el orden por nombre, y no de cuántas pierde en total.

**Qué le dice esto a la guía (situación S5).** El piloto secuencial sirve para **descartar rápido un inspector malo**: aquí bastaron de 9 a 54 malas. Aceptar uno bueno, en cambio, sigue pidiendo muchas malas: al menos 95 sin pérdidas, y unas 209 en promedio si su no detección es justo 2 %. Si la planta necesita que los dos riesgos queden en 5 % de verdad, el corte a las 386 malas no alcanza. Habría que ajustar los límites y volver a simular el plan antes de usarlo; aquí no se probó cuánto (**no verificado**).

## C2b · Jerárquico con assurance (situación S3)
1. **Sets que entran, fijados ahora:** los que tienen fotos reales de golillas, umbral conformal finito y al menos una mala: MANTA roja (74 malas), MANTA amarillo-verde (72), saksit (17), Edge Impulse (103) y Washer Classifier (3). **Quedan fuera** Kaggle, porque son dibujos, y renuka-p, porque su umbral es infinito: con tan pocas buenas no retira nada, y eso no mide al detector.
2. **Modelo, por método:** las perdidas de cada set siguen una binomial con su propia tasa, y las tasas de los sets salen de una misma Beta(α, β). Es el modelo de la sección 5.3 de BDA3, el del ejemplo de las ratas, con su prior p(α, β) ∝ (α + β)^(−5/2) (ecuación 5.9). La posterior de (α, β) se calcula en una grilla sobre (log(α/β), log(α + β)), con el jacobiano de la ecuación 5.10, igual que en el libro. No hace falta MCMC. La grilla va de −8 a 4 y de −3 a 10. **Control:** si más del 1 % de la masa queda en los bordes de la grilla, la posterior no se concentra, y se informa «con 5 sets el modelo no aprende la población».
3. **Chequeo predictivo** (sección 6.3 de BDA3): para cada set se simulan 4.000 réplicas de sus perdidas desde la posterior, con semilla 0. Si las observadas quedan bajo el percentil 2,5 o sobre el 97,5, el modelo no calza con ese set, y se informa.
4. **Tipo nuevo:** se calcula la distribución predictiva de la tasa de un set nuevo, θ, y la probabilidad de que sea menor al 2 %.
5. **Assurance del piloto:** para n = 10, 20, … 500 malas de un tipo nuevo se simula el piloto: se saca θ de la predictiva, las perdidas de una binomial y la posterior de θ con lo visto. El piloto **sale bien** si esa posterior da P(θ < 2 %) ≥ 95 %. La assurance de n es la fracción de pilotos que salen bien, con 4.000 simulaciones por n y semilla 0. Se informa la curva y el primer n donde pasa el 50 % y el 80 %, o «no se alcanza».

**Qué se espera.** En e13 los métodos pierden entre el 5 % y más de la mitad de las malas en MANTA, y saksit y Edge Impulse dan otras tasas. Se espera una población ancha, con la tasa de un tipo nuevo probablemente sobre el 2 %. En ese caso la assurance no llega al 80 % con ningún n: **la hipótesis principal de la v7 falla para estos métodos**, y la lectura para una planta es «no gastes en un piloto hasta mejorar el detector». La hipótesis se cumple solo si algún método muestra tasas bajas y parecidas entre sets. Las dos respuestas se publican.

### C2b · Precisiones del 29 nov 2026, anotadas antes de correr
1. **Desviación forzada: la clásica tiene 4 sets.** En Edge Impulse, e13 la marcó «no aplica», porque no mide el 90 % de las piezas. Sus dos modelos usan MANTA (2), saksit y Washer Classifier. Los otros 5 métodos usan los 5 sets.
2. **Pérdidas:** en MANTA salen de `retira` en `e13_metodos_puntajes.csv`; en los otros sets, de `n_malas − malas` en `e13_informa.csv`. Todas con el umbral de e13.
3. **Grilla:** 500 × 500 puntos. La posterior es proporcional a αβ(α + β)^(−5/2) por el producto de las beta-binomiales (ecuaciones 5.8 a 5.10). Los pares (α, β) se sacan por celda, según su masa, con un salto uniforme dentro de la celda, como en BDA3.
4. **Bordes:** la franja del 5 % exterior de cada eje. Si guarda más del 1 % de la masa, se informa «con estos sets el modelo no aprende la población».
5. **Chequeo predictivo:** las réplicas usan la misma θ_j de cada set, sacada de su posterior (BDA3, 6.3). Un set no calza si P(y_rep ≥ y) o P(y_rep ≤ y) baja de 2,5 %. Como lectura secundaria se repite con una θ nueva de la población, que pregunta si el set se parece a los demás.
6. **P(θ_nuevo < 2 %)** se calcula exacta en la grilla. La predictiva de θ_nuevo sale de 4.000 sorteos.
7. **Assurance:** la posterior de θ al terminar el piloto actualiza también la grilla con lo que vio el piloto, porque un tipo nuevo también enseña sobre la población. Como P(θ < 2 % | y) baja cuando y sube, se busca la mayor y que sale bien para cada n, y la assurance es la fracción de pilotos con esa y o menos. Todo usa un solo generador de semilla 0, método por método y en el orden de la lista.
8. **Prueba con datos sintéticos** (población Beta(2, 48), 80 malas por grupo): con 30 grupos, el modelo recupera la media poblacional (0,0397 contra 0,04); con 5 queda ancho, como se espera.
9. **Dónde corre:** en norea (CPU), con `scripts/v7_c2b_jerarquico.py`.

### C2b · Resultado (29 nov 2026, 86 s en norea)
**La hipótesis principal de la v7 falla con estos detectores, tal como se esperaba.** Ningún método llega al 50 % de assurance, ni con 500 malas en el piloto. El mejor es PatchCore: solo el 16 % de los pilotos saldría bien. El modelo sí aprende la población, pero aprende que es muy ancha: saber cómo le fue al inspector con otras golillas dice poco de cómo le irá con una nueva. La lectura para una planta es la que quedó escrita antes de correr: **no gastes en un piloto hasta mejorar el detector.**

![Modelo jerárquico: pérdidas por set, tipo nuevo y assurance](../figuras/v7_c2b_jerarquico.png)

| Método | Sets | Tipo nuevo: pérdida esperada (mediana y 90 %) | P(θ_nuevo < 2 %) | Assurance con 500 malas |
|---|---|---|---|---|
| `clasica_4` | 4 | 68 % (12 a 99 %) | 0,02 | 2 % |
| `clasica_v3_6` | 4 | 63 % (25 a 97 %) | 0,01 | 1 % |
| `patchcore_propio` | 5 | 37 % (casi 0 a casi 100 %) | 0,16 | 14 % |
| `patchcore` | 5 | 33 % (casi 0 a casi 100 %) | 0,18 | 16 % |
| `padim` | 5 | 55 % (4 a 98 %) | 0,04 | 3 % |
| `dinomaly` | 5 | 15 % (0,1 a 76 %) | 0,15 | 12 % |
| `winclip` | 5 | 56 % (4 a 99 %) | 0,04 | 3 % |

Todo está en `resultados/v7_c2b_metodos.csv`, `v7_c2b_sets.csv` y `v7_c2b_assurance.csv`.

**Controles:**
- **Grilla:** la masa en los bordes queda bajo el 1 % en los 7 métodos; la más alta es PatchCore, con 0,83 %. La posterior se concentra, así que la conclusión no sale de una grilla corta. Con 5 sets, igual queda cerca del límite.
- **Chequeo predictivo:** ningún set queda fuera, ni con su propia θ ni con una θ nueva de la población. No es una buena noticia: la población es tan ancha que cualquier set cabe. Con 5 sets el chequeo tiene poca potencia para detectar un set raro.

**Cómo se ve la assurance.** Con menos de 70 a 100 malas (según el método), ningún piloto puede salir bien: ni perdiendo 0 alcanza el 95 % de confianza. Desde ahí, sale bien si pierde 0. Con 500 malas sale bien si pierde 5 o menos. La assurance se estanca en vez de subir con más malas. Un piloto solo sale bien si la no detección real del tipo nuevo ronda el 1 % o menos. La población le da poca probabilidad a una no detección tan baja: P(θ_nuevo < 2 %) va de 0,01 a 0,18 según el método. Más malas no cambian esa probabilidad; solo la miden mejor.

**Lo que no se esperaba.** PatchCore tiene más P(θ_nuevo < 2 %) que Dinomaly (0,18 contra 0,15), aunque pierde el doble de malas en total (95 contra 48 de 269). Pasa porque los sets de PatchCore están más repartidos: pierde 0 de 17 en saksit y 52 de 103 en Edge Impulse. Eso da una población más ancha, con más chance de un tipo nuevo muy bueno, pero también de uno muy malo. Por eso P(θ_nuevo < 2 %) no sirve para ordenar métodos: mide lo ancha que es la población, no solo lo bueno que es el método.

**Qué le dice esto a la guía (situación S3).** La herramienta funciona: con 30 sets sintéticos recupera la población. Pero solo ayuda si el inspector se comporta parecido en todos los sets. Con estos 5 sets de golillas, un mismo método cambia mucho de un set a otro. PatchCore pierde el 0 % en saksit y el 50 % en Edge Impulse; PaDiM, el 18 % y el 90 %. El modelo lo dice: no se puede pedir prestada evidencia de otros sets. Para una planta, eso significa que primero hay que mejorar el detector y después medir. Ese diagnóstico ya es una respuesta útil de la guía.

## Lo que no se hace
- Recalibrar umbrales de e13, elegir un método con estos resultados o cambiar el criterio del ADR 0017.
- Tocar las buenas nuevas de D3 o bajar datos nuevos.
- Usar Kaggle (dibujos) como si fueran golillas reales.
- Subir imágenes o máscaras al repo: solo la tabla de áreas.

## De dónde salen los números ([regla del ADR 0020](0020-regla-justificacion-de-valores.md))
| Valor | De dónde sale | Tipo de fuente |
|---|---|---|
| 60 malas para hit/miss y 40 con puntaje | MIL-HDBK-1823A, 4.5.2.2 b | Nivel 2: guía del Departamento de Defensa de EE. UU. |
| Enlace logit, cota por razón de verosimilitud | MIL-HDBK-1823A, apéndice G y definiciones | Nivel 2 |
| p0 = 2 %, p1 = 5 % | Límites «aceptable» y «marginal» del AIAG MSA ([ADR 0017](0017-n0-v2-estado-del-arte.md)) | Secundaria del nivel 1 |
| α = β = 5 % | La confianza del 95 % que usa todo el repo | Nivel 3 |
| 95, 386 malas; rechazo con 4, 5 y 6 perdidas | Límites de Wald y binomial exacta (`scripts/v7_tamanos_muestra.py` y cálculo de los límites) | Nivel 3: cálculo mostrado |
| Prior (α + β)^(−5/2), grilla en (log(α/β), log(α + β)) | BDA3, sección 5.3, ecuaciones 5.9 y 5.10 | Nivel 2: libro de referencia |
| Rango de la grilla y control del 1 % en los bordes | Elegidos para que la grilla cubra de sobra; el control dice si no alcanza | Nivel 3 |
| 4.000 réplicas y simulaciones, semilla 0 | Error de Monte Carlo de una proporción bajo 0,8 puntos (√(0,25/4.000)) | Nivel 3 |
| Assurance de 50 % y 80 % | Puntos de lectura, no criterios: el 80 % es la potencia usual en el diseño de ensayos (convención, sin fuente leída) | Sin justificación fuerte; solo se informa |
| Grupo «otros» bajo 9 malas | Los 4 tipos con 9 malas o más en alguna golilla de MANTA | Nivel 3 |

Volver al [árbol](../arbol.md).
