# De dónde sale cada valor (auditoría del 28 nov 2026)

Regla del [ADR 0020](adr/0020-regla-justificacion-de-valores.md): cada parámetro, umbral o valor de medición o comparación lleva su justificación. Lo ideal es que salga de una norma o sea más exigente que ella; si no hay norma, se dice y se cita la referencia o la razón estadística. Lo que no tiene justificación queda **para la v6**, sin cambiar e13.

Auditoría de solo lectura sobre el código y los ADR (repo en el commit e53bc3e). Las justificaciones son las que da el propio repo. «ADR 0017 §X» es una sección de [ADR 0017](adr/0017-n0-v2-estado-del-arte.md). Estado: **justificado**, **débil** (hay razón, pero sin norma ni referencia) o **para la v6** (sin justificación).

| # | Valor | Dónde se usa | De dónde sale | Tipo de fuente | Estado |
|---|---|---|---|---|---|
| 1 | α = 3 % (umbral conformal) y mínimo de 33 buenas que calibran | `e13` `ALFA`; `decision.umbral_conformal` | ADR 0017 §Protocolo 6: con 289 que calibran la tasa real sigue Beta(8, 282), media 2,8 %, pasa del 5 % con prob. 2 % (Bates et al., Prop. 1, arxiv 2104.08279). 33 = α ≥ 1/(n+1) (Angelopoulos y Bates, apéndice D; ADR 0015). Queda bajo el 5 % del AIAG | razón estadística | justificado |
| 2 | Fórmula del umbral: puntaje ⌈(n+1)(1−α)⌉ | `decision.umbral_conformal` | Docstring: Angelopoulos y Bates §1 y apéndice D (arxiv 2107.07511) | paper | justificado |
| 3 | α/2 = 1,5 % por parte en la fusión | ADR 0015/0016 (e13 no fusiona) | ADR 0015: «para que las dos juntas no pasen del 3 %» (cota de unión) | razón estadística | justificado |
| 4 | Los 66 de α/2 (mínimo de buenas con α/2) | ADR 0015 §Tamaño de la calibración; regla Roboflow | ADR 0015: 1/(n+1) ≤ 1,5 % ⇒ n ≥ 66 | razón estadística | justificado |
| 5 | No detección ≤ 2 % y falsas ≤ 5 % (clase «aceptable») | `decision.AIAG`, `clase_aiag`; `e13.elegir` | ADR 0017 «De dónde salen los números»: AIAG MSA 4.ª ed., números tomados de guías secundarias (TechieQuality 2024); el ADR admite que el manual es pagado y no se leyó | norma (secundaria) | justificado |
| 6 | Clase «marginal» (≤ 5 % y ≤ 10 %) y efectividad ≥ 90 % (marginal ≥ 80 %) | `decision.AIAG`; ADR 0017; `estado-del-arte.md` §6 | El mismo criterio AIAG, misma fuente secundaria | norma (secundaria) | justificado |
| 7 | 100 ms por pieza (600 piezas/min) | `e13` `MS_MAX` | ADR 0017: clasificadora óptica de golillas hasta 600 pzas/min (Fastener+Fixing 2021) y guía Keyence de 20–100 ms; «ninguna norma fija la latencia» | fabricante | justificado |
| 8 | 50 piezas para medir latencia, mediana, 3 de calentamiento | `e13.mediana_ms`, `N_LATENCIA` | P6 (abajo): con 50 piezas, el IC95 de la mediana va del valor 18.º al 33.º (orden binomial). Para el p99 del ADR 0019 hacen falta 299 piezas. Los 3 de calentamiento siguen sin razón | razón estadística | justificado (las 50); débil (los 3) |
| 9 | 4 hilos de CPU | `e13.latencias` | ADR 0017: «CPU del servidor (Intel i3-9100, 4 núcleos)». Razón de hardware, sin referencia de que sea la CPU objetivo de una línea | convención propia | débil |
| 10 | Cota de latencia: 15 corridas + 3 de calentamiento; entradas 224/256/252/240/392 px | `scripts/latencia_cota.py` | Docstring lo declara; ADR 0017 §Medición previa lista los tamaños sin razón. No decide | sin justificación | para la v6 |
| 11 | Tope de 2 h de ajuste por tipo (hasta la v8) → presupuesto de 5.000 pasos | `ia.PASOS_DINOMALY`; `ia.TOPE_S = None` desde el 6 dic 2026 (#18, #29) | La receta de Dinomaly en anomalib 2.7.1 (MAX_STEPS_DEFAULT); el tope de tiempo queda solo como seguro opcional y, si corta, se informa | receta del autor | media |
| 12 | Empate de 2 puntos de detección | `e13.elegir` (`max − 0.02`) | P6 (abajo): en e13 no se aplicó (ninguno cumplió). En la v6 lo reemplaza McNemar exacto (ADR 0019) | paper | justificado (v6) |
| 13 | Orden de desempate: clásica, sin entrenamiento, con entrenamiento, texto; luego el más rápido | `metodos.EXPLICA`; `e13.elegir` | ADR 0017: «gana el más fácil de explicar». Hay razón, sin referencia | convención propia | débil |
| 14 | Roboflow: 66 buenas en train+valid (33 ajustan, 33 calibran) | `sello.REGLA` | ADR 0017 §Regla de tamaño: «el mínimo para α = 3 %» (ver fila 1) | razón estadística | justificado |
| 15 | Roboflow: ≥ 20 buenas y ≥ 20 malas de prueba | `sello.REGLA` | P6 (abajo): con 20 malas, una perdida ya es 5 % (marginal); el criterio puntual pide ≥ 50 malas y la prueba con confianza ≥ 149. No cambia e13: ningún set llegaba ni a 20 | razón estadística | justificado (v6: 149) |
| 16 | Margen de recorte del 10 % en Roboflow | ADR 0017 §Qué es una pieza (párrafo original) | Borrado del ADR 0017 el 28 nov 2026 (P6): no tenía razón y el código no lo aplicaba | — | borrado |
| 17 | 1.024 px de lado máximo | `conjuntos.LADO_MAX` | Comentario: renuka-p trae 4.024 × 3.036. Razón del 1.024, ninguna. Afecta solo a sets que informan | sin justificación | para la v6 |
| 18 | Lote de 32 | `ia.LOTE`; PatchCore propio (`ajustar`, bloques de 32) | Comentario: `train_batch_size` por defecto de los datamodules de anomalib | valor por defecto de la librería | justificado |
| 19 | 5.000 pasos de Dinomaly y su receta (lr 2e-3, calentamiento 100, caída coseno a 2e-4, recorte 0,1) | `ia.PASOS_DINOMALY`, `TRAINING_CONFIG` | Comentario: `MAX_STEPS_DEFAULT` de Dinomaly en anomalib 2.7.1 | valor por defecto de la librería | justificado |
| 20 | Semilla 0 (partición, submuestras, bootstrap, giros, coreset, RANSAC, Dinomaly) | `sello.SEMILLA`, `conjuntos.submuestra`, `kcentro`, `ransac`, etc. | Ninguna razón, solo reproducibilidad implícita | convención propia | débil |
| 21 | 2.000 remuestreos del IC del AUC | `e09.auc_ic(n=2000)` | ADR 0017: «(2.000, semilla 0)» sin razón. Solo informa | sin justificación | para la v6 |
| 22 | IC al 95 % (Clopper-Pearson exacto para tasas; bootstrap percentil 2,5–97,5 para el AUC) | `decision.ic_exacto`; `e09.auc_ic` | ADR 0017: informar intervalos según ISO/IEC TS 4213 (solo el índice leído). El 95 % no se argumenta | razón estadística | débil |
| 23 | Radio exterior mediano de 50 px (escala de la clásica) | `clasica.RADIO_OBJETIVO` | ADR 0017: «la del N0 v1» (golillas de las 21 fotos propias, radio ≈ 50 px; Kaggle ≈ 53) | convención propia | débil |
| 24 | «La clásica aplica si mide ≥ 90 %» | `clasica.MIDE_MIN` | P6 (abajo): una pieza que no se mide se retira, así que con menos de 95 % medidas las falsas pasan del 5 % del AIAG. En la v6, 95 %. No cambia e13 (MANTA mide 100 %) | norma (secundaria) | justificado (v6: 95 %) |
| 25 | Coreset 1 % (PatchCore propio) | `PatchCorePropio(coreset=0.01)` | ADR 0017: «el de e09 a e12»; e09 lo eligió entre {100, 10, 1 %} con datos de desarrollo | convención propia | débil |
| 26 | Coreset 10 % (PatchCore anomalib) | `ia.Anomalib("patchcore")` | ADR 0017 §Métodos: «configuración por defecto» de anomalib, sin cita del valor | valor por defecto de la librería | justificado |
| 27 | 5 vistas de MANTA | `conjuntos.VISTAS_MANTA` | Formato del PNG (1.280 × 256); `vistas_manta` falla si no calza. El repo no cita dónde lo dicen los autores | paper | débil |
| 28 | 256 → 224 px en el PatchCore propio, sin recorte | `patchcore_propio.LADO`, `a_tensor` | ADR 0017: «las vistas ya vienen centradas»; ADR 0016: «el de e08 a e12» (continuidad con el control) | convención propia | débil |
| 29 | 289/289 (roja) y 292/292 (amarillo-verde) en ajusta/calibra | `sello.mitades` | Mitad y mitad de 578 y 584 (ADR 0017 §Protocolo 3). La razón de partir 50/50 no se da; 289 ≥ 33 cumple fila 1 | convención propia | débil |
| 30 | Conteos de MANTA: 578/584 de entrenamiento; prueba 148+74 y 144+72 | `sello.MANTA_TIPOS` | `distribution.md` de figshare, verificado contra las carpetas (`ValueError` si no calzan) | fabricante | justificado |
| 31 | Mitad si no cabe: submuestra de piezas, lote a la mitad | `ia._banco`, `ia._entrenar` | ADR 0017 §Protocolo 4: regla de recursos, sin razón de la mitad | convención propia | débil |
| 32 | Perfil: polaridad con percentiles 0,2/50/99,8 y mayoría > 50 %; vista de arriba = la que más mide, desempate por excentricidad | `clasica.golilla_clara`, `perfil` | «regla de e10» sin etiquetas (ADR 0014); sin referencia externa | convención propia | débil |
| 33 | Cadena P1: cierre 17×17 a ¼ de escala, mediana 5, Gauss σ=2, ×200 | `preproceso.py` | ADR 0006 eligió el método (IoU), no estas constantes | sin justificación | para la v6 |
| 34 | Cadena P2: Otsu; limpieza con 5 % del área y peso 0,05 en piezas que tocan el borde | `segmentacion.py` | ADR 0007: Otsu por IoU y velocidad; las constantes de `limpiar` no tienen razón | sin justificación | para la v6 |
| 35 | Cadena P3: banda ±3 px (elipse 7×7), Canny a 0,5·p95 del gradiente y 0,4 de ese alto, corrección parabólica ±0,5 px | `bordes.py` | Docstring de `_umbrales_banda`: umbral según el contraste del propio borde (corrección 27 nov). Los factores 0,5/0,4 y p95 no tienen razón; ADR 0008 eligió el método | convención propia | débil |
| 36 | Cadena P4: RANSAC con 300 hipótesis y tolerancia 1,5 px | `medicion.ransac` | ADR 0009 los fija y los prueba en sintéticas; no explica por qué esos números | convención propia | débil |
| 37 | Cadena P5: armónicos 2–16, 128 bins, hueco > 20 px, K5, erosión | `rasgos.py` | Docstrings describen qué hacen, no por qué esos valores | sin justificación | para la v6 |
| 38 | 4 rasgos de `calibracion.json` y Mahalanobis (StandardScaler + Ledoit-Wolf) | `clasica.COLUMNAS`, `decision.Mahalanobis` | ADR 0010: selección hacia adelante, parar con mejora < 0,002 o 6 rasgos (valores sin razón); ADR 0011: Mahalanobis por A/R/B/C | convención propia | débil |
| 39 | p = 0,999 de Mahalanobis (χ²/Hotelling) | `decision.Mahalanobis`; `calibracion.json` | ADR 0011 justifica Hotelling, no el 0,999. Solo lo usan el inspector v1 y e06–e11; desde e13 el umbral es conformal (alcance en el docstring de `decision.py`, P6) | sin justificación | fuera de alcance (v1–v4) |
| 40 | Otros modelos de `decision.py`: k=6 MAD, IsolationForest 200, OCSVM ν=0,05, árbol prof. 3, kNN 3, RF 200 | `decision.modelos()` | ADR 0011 compara modelos; los hiperparámetros no se argumentan. No se borran porque e06–e11 los usan para reproducir los ADR 0011–0014; e13 no los usa | sin justificación | fuera de alcance (v1–v4) |
| 41 | PatchCore propio: 8 simetrías si hay < 50 vistas | `patchcore_propio.POCAS` | Comentario: «como e09 y e11» | convención propia | débil |
| 42 | PatchCore propio: avg-pool 3, proyección a 128 dim, capas l2+l3, ResNet-18 | `patchcore_propio.py` | Comentario: «como PatchCore» (Roth et al.), sin la cita del valor | paper | débil |
| 43 | WinCLIP: `k_shot = 0`, clase «washer» | `ia.CLASE_WINCLIP` | ADR 0017: valor por defecto, «sin buscar otro» | valor por defecto de la librería | justificado |
| 44 | Pocas muestras: 1, 4, 16, 64 piezas y 5 semillas | `e13.POCAS_N`, `POCAS_SEMILLAS` | ADR 0017 §Cómo se informa: solo enunciado. Solo informa | sin justificación | para la v6 |
| 45 | Humo: 40 piezas por clase, 20 pasos de Dinomaly, 5 piezas de latencia | `e13` `--humo` | Prueba de funcionamiento, no decide ni se publica | convención propia | débil |
| 46 | p < 0,05 (McNemar exacto, dos colas) para la dominancia | `scripts/combinaciones.py` | ADR 0019: prueba estándar para comparar dos clasificadores en el mismo conjunto (Dietterich, 1998, *Neural Computation* 10(7)); el 95 % es la confianza de los IC del ADR 0017 | paper | justificado |
| 47 | Punto ROC con ≤ floor(5 % · buenas) falsas | `scripts/combinaciones.py` | ADR 0019: el criterio de falsas del AIAG (fila 5) | norma (secundaria) | justificado |
| 48 | 1 a 3 finalistas en la prueba sellada | ADR 0019 | Sin razón todavía | sin justificación | para la v6 |
| 49 | Latencia de una combinación: media ≤ 100 ms por pieza (ritmo) | ADR 0019, desde la v6 | 600 piezas/min de una clasificadora óptica de golillas (la misma fuente de la fila 7); con una cola, el ritmo lo fija la media | fabricante | justificado |
| 50 | Latencia de una combinación: p99 ≤ plazo cámara→boquilla (≈ 280 ms a 600 piezas/min) | ADR 0019, desde la v6 | 250 mm, captura de 5 ms y válvula de 10 ms del ADR 0012; el p99 sale de su criterio (≥ 99 % de las malas marcadas fuera), que es propio; los ≈ 850 mm/s se interpolan de su tabla | convención propia | débil |
| 51 | ≥ 149 malas por tipo en la prueba sellada nueva | ADR 0019 | 1 − 0,05^(1/n) ≤ 0,02 ⇒ n ≥ 149: no detección < 2 % con 95 % de confianza y ninguna falla (el cálculo del ADR 0017); la VDI 2632-3.1 decide con una prueba de hipótesis | razón estadística | justificado |
| 52 | Corrección de Holm con 2 o 3 finalistas | ADR 0019 | Holm, 1979, *Scandinavian Journal of Statistics* 6(2): controla el error de familia sin ser tan conservador como Bonferroni; la cita no se leyó en la fuente | paper | débil |

Constantes ignoradas por no afectar resultados: tamaños de figura, colores, fuentes, trozos de memoria (65.536), tolerancias numéricas (1e-12, 1e-9).

## Valores «para la v6», de más a menos peso en el resultado

1. **Empate de 2 puntos (12).** Decide quién gana entre los que cumplen. Fuente posible (por verificar): IC exacto de la detección con 72–74 malas, o la prueba de hipótesis de la VDI 2632-3.1; calculable con `ic_exacto`.
2. **50 piezas y 3 de calentamiento (8).** Decide si un método pasa los 100 ms (PatchCore propio y PaDiM andan cerca según la cota). Fuente posible (por verificar): IC no paramétrico de la mediana con n = 50 (razón estadística), y la latencia en ISO/IEC TS 4213.
3. **«La clásica aplica si mide ≥ 90 %» (24).** Puede excluir a la clásica de un tipo. Fuente posible (por verificar): reusar el 90 % de efectividad del AIAG, o VDI 2632-3.
4. **Roboflow ≥ 20 buenas y ≥ 20 malas (15) y margen del 10 % (16).** El 20/20 define qué sets deciden y contradice el cálculo de 149 malas del propio ADR; derivarlo de ese cálculo o de la VDI 2632-3.1 (por verificar). El 10 % está obsoleto: conviene borrarlo del ADR.
5. **Tope de 2 h (11).** Afecta a Dinomaly. Fuente posible: múltiplo del tiempo de ajuste medido en la corrida de humo (razón empírica), por verificar.
6. **Constantes de la cadena clásica P1–P5 (33, 34, 37).** Fijan si la clásica mide. Fuentes posibles (por verificar): documentación de OpenCV y los papers de Canny, Otsu y Fischler-Bolles; o derivarlas de la dispersión medida (0,155 px, ADR 0008) para fijar tolerancias.
7. **p = 0,999 y modelos extra de `decision.py` (39, 40).** No entran a la decisión de e13: retirarlos o marcarlos como fuera de alcance.
8. **1.024 px (17).** Solo sets informativos. Fuente posible: ser mayor que el lado de entrada de cualquier red (224–392 px), por verificar.
9. **2.000 remuestreos (21) y pocas muestras 1/4/16/64 y 5 semillas (44).** Solo informan. Fuente posible (por verificar): Efron y Tibshirani para el bootstrap; el rango 1–64 de AnomalyDINO/WinCLIP para la curva.
10. **Cota de latencia: 15 corridas y tamaños de entrada (10).** No decide. Alinear con la regla de la fila 8 y citar el tamaño por defecto de cada red en anomalib.

## Justificación de los 6 que más pesan (28 nov 2026, P6)

Nada de esto cambia e13 ni su decisión: cada valor se revisó contra lo que pasó en la corrida y se anota si la habría cambiado. Lo nuevo rige desde la v6.

| Valor | Justificación | ¿Cambia e13? | Desde la v6 |
|---|---|---|---|
| **Empate de 2 puntos (12)** | Con 72–74 malas, 1 pieza vale 1,4 puntos, así que «2 puntos» es una pieza de diferencia: ruido. Comparar dos métodos sobre las mismas piezas es una prueba de McNemar (Dietterich, 1998), la del [ADR 0019](adr/0019-v6-metodo-de-seleccion.md) | No: ninguno cumplió y la regla no se usó | Empate = McNemar exacto con p ≥ 0,05 |
| **50 piezas de latencia (8)** | La mediana de 50 piezas tiene un IC95 sin supuestos entre los valores ordenados 18.º y 33.º (cobertura 96,7 %, por la binomial con p = 0,5): basta para la mediana de un método de tiempo casi constante. Para el p99 que pide el ADR 0019 no basta: el máximo de n piezas acota el p99 con 95 % de confianza solo si 1 − 0,99ⁿ ≥ 0,95, o sea, n ≥ 299 | No: los que caben en 100 ms (las clásicas, 13 ms) y los que no (≥ 192 ms) están lejos del límite | 300 piezas: mediana con su IC y p99 acotado por el máximo |
| **«La clásica aplica si mide ≥ 90 %» (24)** | Una pieza que la clásica no logra medir se retira siempre. Si mide menos del 95 % de las buenas, sus falsas pasan del 5 % del AIAG solo por eso, y ya no puede cumplir. El 90 % no tenía razón; el 95 % sale del criterio | No: en MANTA mide el 100 %; en Kaggle (88 %) y Edge Impulse (68–70 %) no aplica con ninguno de los dos | 95 % |
| **Roboflow 20/20 (15) y margen del 10 % (16)** | Con el criterio puntual del AIAG, 1 mala perdida de 20 ya es 5 % (marginal), así que con menos de 50 malas «aceptable» exige no perder ninguna. Para decidir con 95 % de confianza hacen falta 149 ([ADR 0019](adr/0019-v6-metodo-de-seleccion.md)). El margen del 10 % se borró | No: ningún set de Roboflow llegaba ni a 20 malas de prueba | Un set decide solo con ≥ 149 malas por tipo ([ADR 0021](adr/0021-v6-datos-sin-fotos-propias.md)) |
| **Tope de 2 h de ajuste (11)** | No es un valor técnico: es el presupuesto de la GPU compartida (el candado frena los servicios del servidor), para que e13 cupiera en una noche. Se declara como restricción de recursos | No cambia la decisión: Dinomaly fue cortado a ~3.940 de 5.000 pasos y quedó como cota inferior, pero no cumple la latencia ni en GPU | Tope por pasos (los 5.000 de la receta); si no caben, el resultado se informa como cota inferior |
| **Constantes de la cadena clásica P1–P5 (33, 34, 37)** | Se fijaron en la v1 con las fotos propias; los ADR 0006 a 0010 eligieron el método, no los números. No hay norma que las fije. La justificación posible es empírica: cuánto cambia la medición si cada constante sube o baja a la mitad | No se puede saber sin medir | Análisis de sensibilidad (±50 %) en los sets de desarrollo; la que cambie el resultado lleva su razón y la que no, se marca «no sensible» |

## Normas y referencias: qué se leyó en la fuente primaria y qué no (6 dic 2026, #21)

Resumen de lo que dicen los ADR 0017, 0019 y 0022 y las notas de arriba; no se consultó ninguna fuente nueva. Mientras una norma figure aquí como «secundaria» o «solo ficha e índice», el repo **no afirma conformidad normativa**: dice que sus requisitos «se toman de» ella.

| Norma o referencia | Para qué se usa | Qué se leyó | Fuente |
|---|---|---|---|
| AIAG MSA, 4.ª ed. (análisis por atributos) | Filas 5, 6, 24 y 47: no detección ≤ 2 %, falsas ≤ 5 %, efectividad ≥ 90 % | Guías que lo resumen (TechieQuality, 2024; Minitab). El manual es pagado y no se leyó | **Secundaria** |
| VDI/VDE/VDMA 2632-3:2017 y 2632-3.1:2020 | Cómo se acepta un sistema de visión que clasifica (prueba de hipótesis, plan de muestreo) | La ficha del VDI y el índice en DIN. Es pagada y sus números no se leyeron | Primaria, **solo ficha e índice** |
| ISO/IEC TS 4213:2022 | Qué se informa de un clasificador (matriz de confusión, IC, latencia) | Solo el índice; iso.org bloqueó la lectura con una verificación anti-bots, que no se saltó | Primaria, **solo ficha e índice** |
| ISO 3269:2019 e ISO 2859-1 (en Chile, NCh44:2007) | Contexto: aceptar lotes de fijaciones por muestreo | Solo la ficha de cada una | Primaria, **solo ficha** |
| ISO 7089 e ISO 4759-3 | Dimensiones y tolerancias de la golilla plana (para medir en mm, más adelante) | La tabla de Westfield Fasteners | **Secundaria** |
| MIL-HDBK-1823A (POD) | Curva POD y su tamaño de muestra (ADR 0022) | Completo (171 páginas), desde una copia en Internet Archive del sitio statistical-engineering.com; es solo una guía | Primaria (copia archivada) |
| Fastener+Fixing (2021) y guía de Keyence | Fila 7: 100 ms por pieza | Las páginas web | Fabricante: **ninguna norma fija la latencia** |
| Papers (Bates et al., arXiv 2104.08279; Angelopoulos y Bates, arXiv 2107.07511; Clopper y Pearson, 1934; BDA3, capítulos 5 y 6.3; MANTA, CVPR 2025) | Umbral conformal, IC exactos, modelo jerárquico y datos | Registros de Crossref, resúmenes y PDF de los autores (BDA3: índice y capítulo 5). Qué artículos se leyeron completos: **por confirmar** | Primaria, alcance **por confirmar** |
| Dietterich (1998) y Holm (1979) | Filas 12, 46 y 52: McNemar y corrección de Holm | La fila 52 dice que la cita de Holm no se leyó en la fuente. Dietterich: **por confirmar** | Por confirmar |

Para pasar «secundaria» a «primaria» hace falta una copia legal del AIAG MSA (por ejemplo, de la biblioteca de la USACH, como dice el ADR 0017) y de la VDI 2632-3; hasta entonces las filas 5, 6, 24, 47 y 51 siguen con su fuente secundaria.
