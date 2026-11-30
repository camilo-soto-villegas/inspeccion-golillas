# ADR 0022 · v7: certificar un inspector cuando no hay datos para certificarlo

**Estado:** propuesta, pedida por Camilo el 29 nov 2026 · **Fecha:** 2026-11-29 · **Nivel:** N0 (objetivo de la v7) · No toca la corrida de e13 ni el criterio del [ADR 0017](0017-n0-v2-estado-del-arte.md) · Reemplaza la meta de la [v6](0019-v6-metodo-de-seleccion.md) (decidir con una prueba sellada de 149 malas), pero conserva su embudo y el protocolo D3 del falso rechazo ([ADR 0021](0021-v6-datos-sin-fotos-propias.md))

> **Nota del 30 nov 2026 ([#4](https://github.com/camilo-soto-villegas/inspeccion-golillas/issues/4)):** este ADR dice «certificar» donde solo hay una demostración estadística. Desde el [ADR 0024](0024-v8-demostrar-cumplimiento-y-alcance.md) se dice **demostrar cumplimiento**, con su definición: una cota unilateral del 95 % en una prueba sellada de una población declarada. Certificar exigiría además R&R, metrología, el mecanismo de rechazo y estabilidad, y el repo no lo hace. El nombre del archivo se conserva para no romper los enlaces.

## Contexto: el problema real que apareció
La v5 y la v6 buscaban un inspector que cumpliera el criterio «aceptable» del AIAG: no detectar como máximo el 2 % de las malas y retirar como máximo el 5 % de las buenas. Para **demostrar** el 2 % con 95 % de confianza hacen falta **149 malas de un mismo tipo, sin perder ninguna**. Esta es la cuenta de cero fallas: (1 − 0,02)^149 ≤ 0,05.

Dos búsquedas el 28 nov 2026 ([ADR 0021](0021-v6-datos-sin-fotos-propias.md)) dejaron esto claro: **ningún set público de golillas trae 149 malas de un tipo**. El que más trae es MANTA, con 74 y 72, y esas malas ya se usaron en e13. Fabricar un set propio queda fuera: haría falta la máquina que produce las golillas para que las fallas sean reales, y eso cuesta tiempo y dinero (decisión de Camilo, 28 y 29 nov).

No es un problema de este proyecto, sino de la industria: **las fallas son raras**. Una planta buena produce pocas malas, así que validar un inspector con cientos de malas reales es caro en cualquier fábrica. La v7 cambia la pregunta:

> **¿Cómo se valida un inspector cuando hay pocas malas, y cuántas piezas necesitaría una planta para aceptarlo?**

Lo que se entrega deja de ser solo un detector. Es un **método de validación** que un ingeniero le puede llevar a un fabricante, con números y normas.

## El árbol de la v7

```mermaid
flowchart TD
    P["¿Cómo se valida un inspector<br/>con pocas malas?"] --> A["Rama A · Cerrar la búsqueda de datos"]
    A -->|"aparece un set con 149 malas de un tipo"| V6["Vuelve el embudo de la v6<br/>con prueba sellada"]
    A -->|"no aparece (regla de parada)"| B["Rama B · Catálogo de herramientas matemáticas"]
    B --> F["Filtro con 6 criterios<br/>(lista larga → 1 a 3 finalistas)"]
    F --> R["Pre-registro: fijar el análisis<br/>antes de correrlo, como D3"]
    R --> C["Rama C · Aplicar a los puntajes que ya existen"]
    C --> C1["Cota de no detección<br/>más fina"]
    C --> C2["Protocolo de piloto<br/>para una planta"]
    C --> C3["Umbral según costos"]
    C1 & C2 & C3 --> D["Rama D · Reescribir el README<br/>con el problema real primero"]
```

### Rama A · Cerrar la búsqueda de datos (primero)
Ya se revisaron Zenodo, figshare, Hugging Face, Kaggle, Roboflow Universe («washer defect»), Mendeley Data, IEEE DataPort, GitHub, Papers with Code, la web y portales chinos («垫圈 缺陷 数据集»). También piezas anulares parecidas: O-rings, sellos y anillos de retención ([ADR 0021](0021-v6-datos-sin-fotos-propias.md)).

Lo que falta revisar, en una sola pasada y solo con fichas, conteos y licencias, sin bajar imágenes:

| # | Dónde | Por qué puede aparecer algo |
|---|---|---|
| A1 | **Google Dataset Search** y DataCite | Buscan en miles de repositorios a la vez; sirven para confirmar que no se escapó ninguno |
| A2 | **Plataformas chinas de datos:** OpenDataLab, Baidu AI Studio, Tianchi de Alibaba, ModelScope | Muchos papers chinos de defectos en golillas usan sets propios, y algunos se publican ahí y no en GitHub |
| A3 | **Términos en otros idiomas** en Roboflow, Kaggle y GitHub: «arandela», «Unterlegscheibe», «rondelle», «座金» (japonés), «gasket», «spacer», «shim» | La búsqueda en Roboflow fue solo «washer defect» |
| A4 | **Sets de piezas metálicas** que no se han revisado por categoría (por ejemplo MPDD, VisA, MVTec AD 2 o GC10-DET) | Alguno podría traer una pieza anular, aunque no se llame golilla. MVTec AD trae `metal_nut`, que no es golilla (dato de memoria, **no verificado** para estos sets) |
| A5 | **Real-IAD Variety, `retaining_ring`** | Única candidata de la segunda búsqueda. Necesita que Camilo acepte las condiciones en Hugging Face y dé el OK para bajar `realiadvariety_jsons.zip` (2,27 MB, solo etiquetas) |

**Regla de parada, fijada antes de buscar:** la rama A se cierra en una sola sesión. Si no aparece un set con fotos reales, una clase buena, **149 malas o más de un mismo tipo** y una licencia que permita usarlo en un repo abierto, la v7 sigue por la rama B y no se vuelve a buscar. Si aparece, se sella sin abrir imágenes, como la MANTA completa, y vuelve el embudo de la v6.

#### Resultado de la rama A (29 nov 2026): no aparece ningún set, la v7 sigue por la rama B
Se revisó en una sesión, solo con fichas, listados de archivos, nombres de archivo y conteos. No se bajó ninguna imagen, no se aceptó ninguna licencia y no se inició sesión en ningún sitio nuevo.

| # | Dónde y cómo | Qué apareció | Por qué no sirve |
|---|---|---|---|
| A1 | **Google Dataset Search** (13 búsquedas: «washer defect», «washer anomaly detection images», «gasket defect images», «retaining ring defect», «arandela defectos», «Unterlegscheibe Fehler», «rondelle défaut», «垫圈 缺陷», «ワッシャー 欠陥» y otras) y la **API de DataCite** (17 búsquedas parecidas, solo datasets) | Solo lo ya visto: «Simplified washers» (dibujos) y CSEM-MISD (50 golillas, todas malas). Lo demás son lavadoras, sellos de cápsulas de café en Roboflow y datos de O-rings sin fotos | Nada nuevo |
| A2 | **ModelScope** («垫圈», «垫片», «密封圈», «washer»), **OpenDataLab** («washer», «垫圈», «垫片», «gasket», «密封圈», «挡圈», «工业缺陷»), **Tianchi** («垫圈», «垫片», «密封圈», «washer») y **Baidu AI Studio** («垫圈», «垫片», «washer», «垫圈缺陷») | Cero resultados para golilla en los cuatro. Solo sets generales de defectos: KolektorSDD y KolektorSDD2, acero, telas, PCB, tuercas («螺母缺陷检测»), espaciadores de líneas eléctricas (STN PLAD) y robots que manipulan golillas | Ninguno es una golilla ni una pieza anular |
| A3 | **Roboflow Universe** («rondelle», «arandela», «Unterlegscheibe», «座金», «ワッシャー», «gasket defect», «washer ng ok», «washer good bad», «shim spacer defect»), **Kaggle** (API pública: «washer», «rondelle», «ecrou», «gasket», «arandela», «shim», «fastener defect») y **GitHub** (`gh search repos` con los mismos términos) | Ver las tres filas siguientes | — |
| A3 | Roboflow **«pieces»** de Abdelhamid Azanzal ([pieces-1dyut](https://universe.roboflow.com/abdelhamid-azanzal-tj2dp/pieces-1dyut), CC BY 4.0): fotos reales de una cámara, con clases `Rondelle OK` y `Rondelle NOK` (y tuercas y tornillos) | El filtro de la página da **122 fotos con alguna `Rondelle NOK`** y 109 con alguna `Rondelle OK`, de 513 en total, todas de una misma sesión de fotos (nombres P6171206 a P6181737) | No llega a 149 si hay una golilla por foto. Cuántas cajas trae cada foto queda **no verificado**: se ve solo bajando las etiquetas. Aunque fueran más cajas, serían fotos repetidas de las mismas piezas, no 149 piezas distintas |
| A3 | GitHub **[Manheim666/Screw](https://github.com/Manheim666/Screw)**: un cuaderno que clasifica `Rondelle OK` y `Rondelle NOK` | La salida guardada del cuaderno dice **500 fotos `Rondelle NOK` y 500 `Rondelle OK`** (3.000 en 6 clases, 75 malas en su prueba) | Las fotos no están en el repo, no dice de dónde salen y **no tiene licencia**. Que salgan de «pieces», recortadas y aumentadas (6 × 500 desde 513 fotos), es una sospecha **no verificada** |
| A3 | Kaggle **[rubber-gasket-dataset](https://www.kaggle.com/datasets/ashwins13/rubber-gasket-dataset)** (empaquetaduras de goma, CC0, 1.296 fotos) | Los nombres de archivo muestran **72 fotos de origen** aumentadas unas 18 veces, todas con cajas | Sin clase buena y con 72 piezas como máximo |
| A3 | Otros | Roboflow: «Arandela» (108 fotos, ok/nok), «ARANDELA CUADRADA PLANA» (42), «Rondelle» de Bayas (233, falta de tornillo y golilla en un ensamble), varias de gasket con `normal` y `twisted` (135 a 402 fotos) y «Gasket Detection» (6.958 fotos, CC BY 4.0, empaquetadura presente o no en 4 posiciones de un ensamble). GitHub: un repo con 30 golillas buenas y 82 malas sin licencia, y otros sin datos | Pocos, o miden el montaje y no la pieza |
| A4 | **Categorías leídas en la fuente:** MPDD (6: `bracket_black`, `bracket_brown`, `bracket_white`, `connector`, `metal_plate`, `tubes`), VisA (12: velas, cápsulas, castañas de cajú, chicles, snacks, macarrones y 4 PCB), MVTec AD 2 (8: `can`, `fabric`, `fruit_jelly`, `rice`, `sheet_metal`, `vial`, `wallplugs`, `walnuts`), AutoVI (6 piezas de motor y chasis), MVTec LOCO (5) y MVTec AD (`metal_nut` y `screw`). Las listas salen del código de anomalib 2.7.1 en norea y del README de VisA. GC10-DET: según su README, 10 defectos de superficie de lámina de acero | Ninguna categoría es una golilla ni un anillo | — |
| A5 | **Real-IAD Variety, `retaining_ring`** | Sigue detrás de la aceptación en Hugging Face. En el navegador de la app no hay sesión iniciada en Hugging Face, así que las condiciones no se han aceptado | Ver abajo |

**Resultado según la regla de parada: no apareció ningún set** con fotos reales, una clase buena, 149 malas o más de un tipo y una licencia abierta. **La v7 sigue por la rama B y no se vuelve a buscar.**

**A5 es la única puerta que queda abierta, y no frena la rama B.** Si Camilo acepta las condiciones en Hugging Face y da el OK para bajar `realiadvariety_jsons.zip` (2,27 MB, solo etiquetas), se leen los conteos de `retaining_ring` y se aplica la misma regla. Si pasa, vuelve el embudo de la v6 para ese tipo, sabiendo que no es una golilla. **Si Camilo no lo hace antes del commit del pre-registro, A5 queda descartada** y la rama A, cerrada sin set.

**A5 descartada (29 nov 2026, decisión de Camilo):** `retaining_ring` es un anillo de retención y no una golilla, así que no sirve para la pregunta del proyecto. **La rama A queda cerrada sin set.**

### Rama B · Catálogo de herramientas matemáticas (lista larga, después se descarta)
Se hace como el embudo del [ADR 0019](0019-v6-metodo-de-seleccion.md): primero todo lo que podría servir y después un filtro con criterios fijos. Las fuentes y los números de esta tabla son de memoria y quedan **no verificados** hasta leerlos en la fuente primaria, como pide la [regla de justificación de valores](0020-regla-justificacion-de-valores.md).

**Criterios del filtro (todos obligatorios):**
1. **No inventa datos.** Trabaja con piezas reales que ya existen, y cada supuesto queda escrito.
2. **Se puede citar.** Sale de una norma, un manual de la industria o un paper de referencia.
3. **Responde una pregunta de planta:** ¿acepto el inspector?, ¿cuántas piezas necesito para el piloto? o ¿dónde pongo el umbral?
4. **No cambia lo decidido.** Si da otra lectura de e13, se agrega como lectura y no reemplaza la decisión.
5. **Corre en lo que hay:** segundos en el Mac o pocas horas en norea.
6. **Sus supuestos se pueden poner a prueba con los datos**, por ejemplo con un chequeo predictivo posterior.

| # | Herramienta | Qué haría aquí | Fuente a verificar | Primera lectura |
|---|---|---|---|---|
| B1 | Cuenta de cero fallas e intervalo de Clopper-Pearson | Es la vara actual (149 malas) | Clopper y Pearson (1934) | **Línea base:** se queda para comparar |
| B2 | Bayesiano beta-binomial con prior plano o de Jeffreys | Lo mismo que B1, pero como distribución | Gelman y otros, *Bayesian Data Analysis* | Casi igual a B1; aporta poco solo |
| B3 | **Modelo bayesiano jerárquico** (beta-binomial o logístico multinivel) | Estima a la vez la no detección de cada set, tipo de defecto y método, y deja que se presten información entre sí. Sirve como prior para un tipo de golilla nuevo | Gelman y otros; muestreo con NUTS (Stan o PyMC) o con el Metropolis-Hastings propio de [bayes-mh-turbofan](https://github.com/camilo-soto-villegas/bayes-mh-turbofan) | **Candidata fuerte** |
| B4 | **Curva POD** (probabilidad de detección según el tamaño del defecto, análisis «hit/miss») | Modela la detección según el tamaño de cada falla, medido con las máscaras de MANTA. Así una mala grande y una chica no cuentan igual. Da el tamaño mínimo que se detecta al 90 % con 95 % de confianza («a90/95») | MIL-HDBK-1823A, el manual de ensayos no destructivos del Departamento de Defensa de EE. UU. | **Candidata fuerte:** es como se certifica la inspección en la industria aeronáutica, y pide menos piezas que la cuenta de cero fallas (cuántas, **no verificado**) |
| B5 | Estudio de atributos del AIAG MSA (método analítico, curva de desempeño del calibre) | Es la herramienta de la misma norma de donde salen los criterios 2 % y 5 % | AIAG, *Measurement Systems Analysis*, 4.ª ed. | Candidata: revisar cuántas piezas pide y si usa intervalos |
| B6 | **Teoría de valores extremos** (picos sobre un umbral, distribución de Pareto generalizada) | Ajusta la cola de los puntajes de las buenas para fijar el umbral y estimar el falso rechazo con pocas buenas. Así renuka-p dejaría de tener umbral infinito | Coles, *An Introduction to Statistical Modeling of Extreme Values* | Candidata para el falso rechazo |
| B7 | Control de riesgo conformal y «Learn then Test» | Elige el umbral con garantía de muestra finita sobre la no detección | Angelopoulos y Bates (2021–2022) | Revisar: igual necesita malas para calibrar |
| B8 | **Prueba secuencial de razón de probabilidades (SPRT)** y pruebas secuenciales por grupos | En el piloto se revisan malas de a una y se para apenas la evidencia alcanza para aceptar o rechazar. En promedio usa menos piezas que un tamaño fijo | Wald (1945) | **Candidata fuerte** para el protocolo de planta |
| B9 | Planes de muestreo de aceptación y curvas OC (curvas características de operación) | Cómo acepta lotes la industria hoy. Sirve para comparar el inspector con la inspección por muestreo | ISO 2859-1 e ISO 3951 | Candidata para el relato de planta |
| B10 | Tamaño de muestra bayesiano («assurance») | Cuántas malas de un tipo nuevo hacen falta en el piloto, usando B3 como prior | O'Hagan y Stevens (2001) | Va junto con B3 |
| B11 | Teoría de decisión con costos | Elige el umbral según lo que cuesta dejar pasar una mala contra botar una buena | Cualquier texto de decisión bayesiana | Candidata: los costos se toman como supuestos explícitos |
| B12 | Bootstrap (normal o bayesiano) | Intervalos para el AUC y las tasas | Efron (1979) | Probable descarte: con cero fallas no ayuda |
| B13 | Defectos sintéticos (DRAEM, CutPaste) o generados con difusión | Fabricar malas | Zavrtanik y otros (2021); Li y otros (2021) | **Descarte para decidir** por el criterio 1 (ya era la opción B del ADR 0021, que solo informa) |
| B14 | Adaptación de dominio y pesos por cambio de covariables | Juntar sets distintos corrigiendo sus diferencias | Shimodaira (2000) | Probable descarte: el supuesto no se puede comprobar con tan pocas malas |
| B15 | Bandidos y muestreo de Thompson | Elegir qué método validar a medida que llegan piezas | Thompson (1933) | Probable descarte: no hay piezas que lleguen en secuencia |

**NUTS, en una frase:** es la versión de Monte Carlo hamiltoniano que ajusta sola el largo de cada salto. Es el motor que usan Stan y PyMC por defecto. No es un modelo, sino la forma de sacar muestras de B3, igual que el Metropolis-Hastings que Camilo ya programó, pero más eficiente cuando hay muchos parámetros.

**Hipótesis principal, que puede fallar:** con B3 y B10, un tipo de golilla nuevo necesitaría bastante menos que 149 malas en el piloto. Esto falla si los sets son muy distintos entre sí, porque entonces el prior sale ancho y no ahorra piezas. Ese resultado también se publica.

#### Filtro de la rama B (29 nov 2026): tres finalistas
Cada candidata se leyó en su fuente y se pasó por los 6 criterios. Cómo se leyó: el MIL-HDBK-1823A completo (171 páginas) desde la copia de statistical-engineering.com guardada en Internet Archive, porque el sitio original está suspendido y EverySpec no entrega el PDF; el índice y el capítulo 5 de BDA3 en el PDF de los autores; los registros de Crossref; la página de IJCAI; los resúmenes de arXiv; y, para el AIAG, que es pagado, la página de Minitab que resume el manual (**fuente secundaria**). iso.org bloqueó la lectura con una verificación anti-bots, que no se saltó.

| # | Herramienta | Lo que dice la fuente leída | Criterios que no cumple | Veredicto |
|---|---|---|---|---|
| B1 | Cero fallas y Clopper-Pearson | Clopper y Pearson, *Biometrika* 26(4):404–413, 1934 (Crossref) | — | **Línea base:** se queda para comparar |
| B2 | Beta-binomial con un solo grupo | Es B3 con un solo grupo | 3: no responde nada que B1 no responda | Queda dentro de B3 |
| B3 | **Jerárquico bayesiano** | BDA3 (Gelman y otros, 3.ª ed., 2013): el capítulo 5 trata los modelos jerárquicos y la sección 5.1 usa justo este caso: la tasa de tumores en 71 grupos de ratas (70 históricos y uno actual), con una población Beta (tabla 5.1); la 5.3 hace el análisis completo del modelo conjugado; el chequeo predictivo posterior está en la 6.3 y el Monte Carlo hamiltoniano en la 12.4. NUTS: Hoffman y Gelman, *JMLR* 15:1593–1623, 2014 | Ninguno. El 6 se cumple con el chequeo predictivo de la 6.3 | **Finalista**, junto con B10 |
| B4 | **Curva POD** | MIL-HDBK-1823A, 7 abr 2009, «Distribution A», aprobado para uso público. Dice que es **solo una guía y no un requisito** citable. Modela la detección con un modelo lineal generalizado con enlace logit o probit sobre el tamaño o su logaritmo (G.4.1). a90/95 es la cota del 95 % sobre a90, el tamaño que se detecta el 90 % de las veces. **Pide al menos 60 sitios con defecto si el sistema solo dice sí o no, y al menos 40 si da una respuesta numérica** («â»), y con 120 el resultado mejora bastante (4.5.2.2 b). Pide además 3 veces más sitios sin defecto que con defecto (4.5.2.2 c), y que el falso positivo se mida con suficientes oportunidades: 100 para demostrar menos del 1 % (4.5.4) | Ninguno. El 6 se cumple con los diagnósticos del apéndice G | **Finalista** |
| B5 | Método analítico del AIAG | Según Minitab (secundaria): al menos 8 piezas con un valor de referencia conocido, repartidas de forma pareja, **cada una medida 20 veces** | 1 y 5: medir 20 veces la misma pieza exige volver a fotografiarla, y las fotos propias quedan fuera. Con una foto fija, el inspector da siempre la misma respuesta | **Descarte.** Su idea, la curva de desempeño según el tamaño, es la misma de B4. Sus criterios de 2 % y 5 % siguen siendo la vara |
| B6 | Valores extremos | Coles (2001), Springer, capítulo 4, «Threshold Models», pp. 74–91 (Crossref) | 3 y 6: un falso rechazo del 5 % no está en la cola extrema. El umbral conformal ya lo cubre con 33 buenas que calibran, y D3 lo mide con 1.498. Donde serviría (renuka-p, con 4 o 5 buenas) no hay datos para ajustar la cola ni para ponerla a prueba | **Descarte** |
| B7 | Control de riesgo conformal y «Learn then Test» | Angelopoulos y otros, arXiv 2110.01052 (2021) y 2208.02814 (2022) | 1: para controlar la no detección hay que calibrar con malas, y se vuelve a la cuenta de B1. Esto se deduce del resumen, que habla de la tasa de falsos negativos (el cuerpo de los papers **no se leyó**) | **Descarte.** El α conformal de las buenas ya está en uso |
| B8 | **SPRT** | Wald, *Ann. Math. Statist.* 16(2):117–186, 1945; Wald y Wolfowitz, «Optimum character of the sequential probability ratio test», 19(3):326–339, 1948 (Crossref; solo se leyó el registro, no la demostración) | Ninguno | **Finalista** |
| B9 | ISO 2859-1 y curvas OC | iso.org no se pudo leer: el título y la vigencia quedan **no verificados** aquí. En Chile es la NCh44:2007 ([ADR 0017](0017-n0-v2-estado-del-arte.md)) | 3: acepta lotes por muestreo, no un inspector | **Descarte.** Queda para el relato de planta del README |
| B10 | «Assurance» | O'Hagan y Stevens, *Medical Decision Making* 21(3):219–230, 2001; O'Hagan, Stevens y Campbell, *Pharmaceutical Statistics* 4(3):187–201, 2005 (Crossref). La definición exacta no se leyó en el texto (**no verificada**) | Ninguno, si va con B3 | **Finalista**, dentro de B3 |
| B11 | Decisión con costos | Elkan, «The Foundations of Cost-Sensitive Learning», IJCAI-01, pp. 973–977 (ijcai.org) | 6: los costos y la proporción de malas en la planta no están en los datos y no se pueden poner a prueba. Además, necesita la probabilidad de que una pieza sea mala dado su puntaje, y para estimarla hacen falta malas | **Descarte.** La pregunta del umbral pasa a B4 (ver abajo) |
| B12 | Bootstrap | No se leyó: se descarta por los criterios | 3 y 6: con cero fallas el bootstrap da un intervalo de ancho cero | Descarte |
| B13 | Defectos sintéticos | No se leyó | 1 | Descarte para decidir (ya era la opción B del ADR 0021) |
| B14 | Adaptación de dominio | No se leyó | 6: con tan pocas malas no se puede probar su supuesto | Descarte |
| B15 | Bandidos | No se leyó | 3: no hay piezas que lleguen en secuencia | Descarte |

**Las tres finalistas y la pregunta de planta que responde cada una:**
1. **B4, curva POD (MIL-HDBK-1823A).** Responde «¿acepto el inspector, y para qué tamaño de defecto?». Es la que mejor calza con los datos que ya hay. **MANTA trae 74 y 72 malas por tipo, más que el mínimo del handbook** (60 para sí o no, 40 para respuesta numérica), y cada mala tiene su máscara, de donde sale el tamaño. El puntaje de anomalía de cada método es justo la respuesta numérica «â». Por eso, la pregunta que no se podía cerrar con la cuenta de 149 («¿el inspector pierde menos del 2 % de las malas?») se cambia por una que sí se puede cerrar con lo que hay: «¿desde qué tamaño detecta el 90 % con 95 % de confianza?». También responde «¿dónde pongo el umbral?» sin inventar costos, porque el handbook analiza cómo cambian juntos el falso positivo y el a90/95 al mover el umbral. **Límites:** el handbook nació para grietas, que se miden con un solo tamaño. MANTA mezcla 7 u 8 tipos de defecto por golilla, con unas 10 malas por tipo, así que juntarlos es un supuesto que hay que poner a prueba. Las 148 y 144 buenas de prueba no llegan al triple de las malas (222 y 216), pero las buenas nuevas de D3 sí.
2. **B8, SPRT (Wald).** Responde «¿cuántas malas reviso en el piloto antes de decidir?». Se revisan de a una y se para apenas la evidencia alcanza. Cálculo propio (`scripts/v7_tamanos_muestra.py`): para aceptar con no detección de 2 % y rechazar con 5 %, con 5 % de riesgo para cada lado, una prueba de tamaño fijo pide **386 malas**, y el SPRT revisa **218 en promedio si el inspector es bueno y 163 si es malo**, entre 44 % y 58 % menos. **No baja de 149:** la cuenta de cero fallas responde otra pregunta, porque solo aprueba si no se pierde ninguna mala. A un inspector que pierde el 1 % lo aprueba solo el 22 % de las veces (0,99^149). Que el SPRT ahorra piezas frente a la prueba fija con los mismos riesgos sí se cumple.
3. **B3 con B10, jerárquico bayesiano con «assurance».** Responde «¿cuántas malas de un tipo de golilla nuevo necesito, sabiendo cómo le fue al inspector con otros tipos?». Es la hipótesis principal de la v7, y puede fallar si los sets son muy distintos entre sí.

**Qué cambia en la rama C:** C1 pasa a ser B4 (con B3 como segunda lectura), C2 queda con B8 y B10, y **C3 deja de usar costos** y toma el umbral de la curva entre falso positivo y a90/95 de B4.

**Pre-registro: hecho en el [ADR 0023](0023-v7-preregistro-guia-por-datos.md)**, que además ordena la v7 como una guía según los datos que tenga una planta. Antes de correr la rama C, ese commit fija para cada finalista qué datos usa (los CSV de e13 y las máscaras de MANTA), cómo se mide el tamaño de un defecto (área de la máscara o su largo mayor, elegido antes de mirar), qué enlace se usa y cómo se diagnostica, si se juntan los tipos de defecto, los priors de B3, los p0, p1, α y β de B8, y qué resultado se esperaría para cada respuesta. Como D3.

**De dónde salen los números nuevos** ([regla del ADR 0020](0020-regla-justificacion-de-valores.md)):

| Valor | De dónde sale | Tipo de fuente |
|---|---|---|
| 60 sitios con defecto (sí o no), 40 (respuesta numérica), 120 para mejor precisión | MIL-HDBK-1823A, 4.5.2.2 b | Nivel 2: guía del Departamento de Defensa de EE. UU., «solo guía» |
| 3 veces más sitios sin defecto | MIL-HDBK-1823A, 4.5.2.2 c | Nivel 2 |
| 100 oportunidades para demostrar un falso positivo menor al 1 % | MIL-HDBK-1823A, 4.5.4 | Nivel 2 |
| 8 piezas medidas 20 veces | AIAG MSA, 4.ª ed., según Minitab | Secundaria del nivel 1 |
| 386, 218 y 163 malas | `scripts/v7_tamanos_muestra.py`: binomial exacta para la prueba fija y aproximaciones de Wald para el SPRT | Nivel 3: cálculo mostrado |

### Rama C · Aplicar a los puntajes que ya existen
Todo se calcula sobre puntajes que e13 ya guardó (`resultados/e13_metodos_puntajes.csv`, `e13_informa_puntajes.csv`, `e13_metodos_por_defecto.csv`) y las máscaras de MANTA. No hace falta GPU. Como esos puntajes ya se miraron, **la rama C informa y no decide**: muestra el método y lo que costaría aplicarlo en una planta. Lo único que podría decidir es el falso rechazo con las buenas nuevas, que ya tiene su protocolo D3.

- **C1, cota de no detección más fina:** B3 y B4 con los finalistas.
- **C2, protocolo de piloto para una planta:** B8 y B9, más B10. Responde cuántas piezas y en qué orden.
- **C3, umbral según costos:** B11, con costos de escape y de chatarra escritos como supuestos.

Antes de correr cada análisis se fija en un commit qué se calcula, con qué datos y qué resultado se esperaría para cada respuesta. Es lo mismo que se hizo con D3.

### Rama D · Reescribir el README
El README pasa a contar el problema real primero:
1. **Foto o figura:** una golilla buena y una mala de MANTA, y al lado la cuenta de 149.
2. **El hallazgo:** se probaron 8 métodos (6 de IA del estado del arte y 2 clásicos) y ninguno se puede certificar con datos públicos, porque no existen 149 malas de un tipo.
3. **Lo que se hizo con eso:** la cota más fina, la curva POD y el protocolo de piloto, cada uno con su gráfico.
4. **Qué le diría a un fabricante:** cuántas piezas necesita, qué umbral usar y cuánto cuesta equivocarse.
5. Después, como hoy: cómo probarlo, el glosario, el camino de la v1 a la v6 y el detalle técnico.

## Lo que no se hace
- No se vuelve a correr la corrida que decide ni se cambia el criterio del ADR 0017.
- No se fabrican fallas, ni con fotos propias ni sintéticas, para decidir.
- No se bajan imágenes de sets nuevos sin el OK de Camilo, y no se acepta ninguna licencia por él.
- No se lanza el Dinomaly completo.

## Orden de trabajo
1. **Rama A en una sesión**, con la regla de parada. A5 espera la aceptación de Camilo en Hugging Face. **Hecha el 29 nov 2026:** no apareció ningún set; A5 descartada (no es golilla).
2. **Rama B:** verificar en la fuente cada herramienta que quede como candidata fuerte o candidata, y pasar la tabla por los 6 criterios. Quedan de 1 a 3 finalistas, con un commit. **Hecha el 29 nov 2026:** finalistas B4, B8 y B3 con B10.
3. **Rama C:** pre-registro, después el cálculo en el Mac con los CSV que ya existen, con un commit por análisis.
4. **Rama D:** el README nuevo, con sus figuras.
