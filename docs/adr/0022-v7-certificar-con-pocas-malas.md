# ADR 0022 · v7: certificar un inspector cuando no hay datos para certificarlo

**Estado:** propuesta, pedida por Camilo el 29 nov 2026 · **Fecha:** 2026-11-29 · **Nivel:** N0 (objetivo de la v7) · No toca la corrida de e13 ni el criterio del [ADR 0017](0017-n0-v2-estado-del-arte.md) · Reemplaza la meta de la [v6](0019-v6-metodo-de-seleccion.md) (decidir con una prueba sellada de 149 malas), pero conserva su embudo y el protocolo D3 del falso rechazo ([ADR 0021](0021-v6-datos-sin-fotos-propias.md))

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

**A5 es la única puerta que queda abierta, y no frena la rama B.** Si Camilo acepta las condiciones en Hugging Face y da el OK para bajar `realiadvariety_jsons.zip` (2,27 MB, solo etiquetas), se leen los conteos de `retaining_ring` y se aplica la misma regla. Si pasa, vuelve el embudo de la v6 para ese tipo, sabiendo que no es una golilla. Si no se hace en la v7, la rama A queda cerrada sin set.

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
1. **Rama A en una sesión**, con la regla de parada. A5 espera la aceptación de Camilo en Hugging Face.
2. **Rama B:** verificar en la fuente cada herramienta que quede como candidata fuerte o candidata, y pasar la tabla por los 6 criterios. Quedan de 1 a 3 finalistas, con un commit.
3. **Rama C:** pre-registro, después el cálculo en el Mac con los CSV que ya existen, con un commit por análisis.
4. **Rama D:** el README nuevo, con sus figuras.
