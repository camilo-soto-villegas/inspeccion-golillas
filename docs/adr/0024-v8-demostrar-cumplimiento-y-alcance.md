# ADR 0024 · v8: qué significa demostrar cumplimiento, el alcance con datos públicos y la prueba de la guía con la tableta roja de MANTA

**Estado:** aceptada; Camilo aprobó las tres decisiones en el chat el 30 nov 2026 ([#4](https://github.com/camilo-soto-villegas/inspeccion-golillas/issues/4)) · **Fecha:** 2026-11-30 · **Nivel:** N0 (alcance de la v8) · Corrige el lenguaje del [ADR 0022](0022-v7-certificar-con-pocas-malas.md) y la guía del [ADR 0023](0023-v7-preregistro-guia-por-datos.md) · No toca la corrida de e13 ni el criterio del [ADR 0017](0017-n0-v2-estado-del-arte.md) · La sección 4 es un **pre-registro**: se fija en este commit, antes de bajar la tableta roja

## Contexto
La auditoría del 30 nov (#1) mostró que el repo decía «certificar» donde solo hacía una cuenta estadística (#4). También mostró que el 149 se presentaba como el plan recomendado, cuando es solo el mínimo (#6), y que el SPRT de la guía no cumplía sus riesgos (#3). Además, el proyecto no va a tener un dataset propio ni un banco físico ([ADR 0016](0016-n1-v5-fotos-propias.md), rechazado), así que todo tiene que salir de datos públicos. MANTA es la base: es el único set con golillas buenas y malas del mismo montaje y con máscaras.

## 1. Qué significa «demostrar cumplimiento»

> Un inspector **demuestra cumplimiento** de un requisito de desempeño cuando, en una **prueba sellada** de una **población declarada**, con la regla de decisión y el umbral fijados antes de abrirla, la **cota superior unilateral del 95 %** (Clopper-Pearson) de su tasa de error queda bajo el requisito.

| Pieza | Qué es aquí |
|---|---|
| Prueba sellada | Piezas que nunca se usaron para desarrollar, ajustar ni elegir el inspector, con su huella SHA-256 registrada antes de abrirlas, como en e13 |
| Tasas | **No detección** (malas aprobadas) y **falso rechazo** (buenas retiradas), cada una por separado. Las piezas no evaluables cuentan como retiradas ([#2](https://github.com/camilo-soto-villegas/inspeccion-golillas/issues/2)), y el falso rechazo es el total, contando las no medidas ([#7](https://github.com/camilo-soto-villegas/inspeccion-golillas/issues/7)) |
| Población | Un tipo de pieza, con el montaje, la iluminación y el lote del set. No se extrapola a otro tipo, montaje ni material |
| Requisito | 2 % de no detección y 5 % de falso rechazo, la clase «aceptable» del AIAG MSA para sistemas por atributos. Es una **referencia de ingeniería**, porque un inspector visual es un sistema de medición por atributos, no una norma que obligue en golillas. La guía lo deja como parámetro (p₀, p₁): cada planta pone el suyo según su especificación |
| Cota | Unilateral del 95 % (`golillas.estadistica.cota_superior`). La bilateral (`intervalo_bilateral`, `ic_exacto`) solo describe, y se rotula ([#5](https://github.com/camilo-soto-villegas/inspeccion-golillas/issues/5)) |
| Plan | (n, c) con el riesgo del fabricante, el del cliente y su curva OC ([#6](https://github.com/camilo-soto-villegas/inspeccion-golillas/issues/6)). Perder c o menos de n es lo mismo que «la cota unilateral queda bajo el requisito» |

**Esto no es certificar.** Una certificación pediría además R&R, trazabilidad metrológica, validar el mecanismo de rechazo, estabilidad en el tiempo y un análisis de riesgos. En el repo, «certificar» solo nombra eso, que no se hace. El ADR 0022 conserva su nombre de archivo, para no romper los enlaces, con una nota que remite aquí.

## 2. Alcance: solo datos públicos, con MANTA como base
La tabla I del suplementario de MANTA (CVPR 2025) quedó copiada en `data/manta_tabla_I.csv`: 38 categorías y 8.617 malas (las cuentas cuadran con el total del paper).

- **Las golillas están entre las piezas con menos malas:** 74 en la roja y 72 en la amarillo-verde. Ninguna pieza mecánica llega a 149; la que más tiene es Terminal, con 122.
- **7 categorías pasan las 149 malas,** ninguna de ellas mecánica: trigo (1.650), maíz (1.400), soya (1.020), arroz (930), **tableta roja (586)**, cápsula (393) y café (296).
- **Licencia:** figshare marca CC BY 4.0 y el sitio del proyecto, CC BY-NC-SA 4.0. Se respeta la más restrictiva, como ya hace `scripts/descargar_datos.py`.

| Qué | Con qué datos | ¿Se demuestra? |
|---|---|---|
| Falso rechazo ≤ 5 % en golillas | Las 1.498 y 1.488 buenas nuevas de la MANTA completa (D3 del [ADR 0021](0021-v6-datos-sin-fotos-propias.md)) | **Sí**, cuando la ola 4 tenga un finalista |
| No detección ≤ 2 % en golillas | Las 74 y 72 malas, ya vistas en e13 | **No.** Solo se estima. Con 0 perdidas, la cota unilateral queda en 3,97 % y 4,08 %; con Dinomaly en la roja (4 perdidas), en 11,9 % |
| La guía completa con datos reales | La tableta roja, nueva y sellable (sección 4) | **Sí, para esa pieza.** No dice nada de golillas: muestra que el procedimiento funciona |
| Fuera de alcance | Golillas metálicas, verificación dimensional, banco de rechazo, R&R, estabilidad y dataset propio | — |

## 3. Qué herramientas quedan en la guía

| Herramienta | Queda como | Números (`golillas/estadistica.py`) |
|---|---|---|
| S1 → **plan (n, c) con curva OC** | El centro de la guía | Demostrar < 2 % pide 149, 236, 313, 386, 456 o 523 malas si se pierden de 0 a 5. Si además se quiere aprobar con 95 % a un inspector que pierde el 0,5 %, el plan es (523, 5); si pierde el 1 %, (1.567, 22). El plan fijo de la v7, (386, 12), demuestra < 5 %, no < 2 % |
| S4 · umbral conformal y falso rechazo | El único requisito que se demuestra en golillas con MANTA | El α del umbral se corrige por las no medidas (`alfa_con_no_medidas`, #7) |
| S5 · **SPRT, calibrado de forma exacta** | Se queda: lo aprobó Camilo ([#3](https://github.com/camilo-soto-villegas/inspeccion-golillas/issues/3)) | Con los límites de Wald, los riesgos reales de la v7 son 5,81 % y 6,77 %. Calibrado (a = 4,33, b = −4,49), quedan ≤ 5 % y ahorra 23 % y 39 % de malas frente a la prueba fija, no 46 % y 56 %. Para el requisito del 2 % (p₀ = 0,5 %, p₁ = 2 %, tope en (523, 5)), los límites son a = 4,48 y b = −5,18 |
| S2 · curva POD | Exploratoria, rotulada | Si se rehace, en mm, con el tamaño físico de la tabla I ([#13](https://github.com/camilo-soto-villegas/inspeccion-golillas/issues/13)) |
| S3 · jerárquico | Exploratorio, rotulado | Con estos sets no se puede pedir evidencia prestada. Queda para después una población más coherente: las 11 piezas mecánicas de MANTA, con el mismo montaje ([#17](https://github.com/camilo-soto-villegas/inspeccion-golillas/issues/17)) |

**Issues de `revisar-después`:** #13, #16 y #17 se cierran cuando #15 rotule la POD y el jerárquico como exploratorios. #19 se arregla solo si la figura de la POD se rehace; si no, se cierra con la rotulación. #28 sigue abierto hasta #30 y #14.

## 4. Pre-registro: la prueba de la guía con la tableta roja
Se fija aquí, **antes de bajar el archivo**. Nada de lo que sigue se cambia después de abrir la prueba. Si algo no se puede cumplir, se anota como desviación con su razón, como en el ADR 0023.

**Datos.** `red_tablet.tar.gz` de la parte «manta-medicine-yellow_tablet/red_tablet/coated_tablet/capsule» de MANTA en figshare (artículo 27934929, archivo 50912811, 2.960.599.048 bytes, MD5 `0fdd02ede1f5c22f94d4257ee337f824`). Se baja a norea **con el OK de Camilo**. Según la tabla I trae 2.865 buenas de entrenamiento y una prueba de 1.186 buenas y 586 malas: se esperan 5.223 archivos con las máscaras. Si los conteos no calzan, se para y se anota.

**Sello.** Igual que la MANTA completa de las golillas: SHA-256 del archivo y del árbol en `scripts/descargar_datos.py`, y la huella de cada imagen en `data/sellos/manta_red_tablet/`, **sin decodificar ninguna imagen**, en un commit antes de abrir la prueba.

> **Sellada el 30 nov 2026,** sin decodificar ninguna imagen (`python scripts/sellar.py tableta` en norea, 25 s). Conteos iguales a la tabla I: 2.865 buenas de entrenamiento, 1.186 buenas y 586 malas de prueba (524 protrusion, 19 fragmentation, 16 scratch, 15 stain, 10 multi_anomalies, 2 indentation). `golillas.sello.partir` usa la misma permutación de `mitades` (semilla 0): las primeras 289 ajustan, las 1.000 siguientes calibran y las 1.576 restantes quedan en `reserva.csv`, selladas y sin uso. SHA-256 de los CSV: ajusta `515837e65c15`, calibra `6557f78e0916`, prueba `6b25465f5a42`, reserva `7dd179d156f5`. Los sellos anteriores se volvieron a verificar y no cambiaron.

**Partición.** De las buenas de entrenamiento, `golillas.sello.mitades` con semilla 0 elige **289 que ajustan**, como en e13 (misma configuración y misma memoria de la GTX 1060), y **1.000 que calibran**. El resto queda sellado y sin uso.

**Métodos.** Los de e13, con su configuración por defecto y sin ajustar nada a la tableta: PatchCore propio, PatchCore, PaDiM, AnomalyDINO, Dinomaly y WinCLIP. La clásica corre solo si su perfil, calculado solo con las que ajustan, dice que aplica (mide ≥ 90 %). Un método que falla, por ejemplo por memoria, se informa como error y no cumple. Cada vista entra con el tamaño de la MANTA Tiny (256 × 256 px), reducida con `cv2.INTER_AREA`.

**Umbral.** Conformal partido con α' = `alfa_con_no_medidas(0,03, no medidas entre las que calibran, 1.000)`. Es el α = 3 % de e13, corregido por las no medidas (#7). Decide `golillas.decision.estados`.

**Qué se demuestra, por método.** Las piezas de prueba se corren **una sola vez**.

| Afirmación | Regla, fijada ahora |
|---|---|
| No detección < 2 % | Pierde **5 malas o menos de 586**: la cota unilateral del 95 % queda ≤ 2 % (con 6 harían falta 590) |
| Falso rechazo ≤ 5 % | Retira **46 buenas o menos de 1.186**, contando las no evaluables |
| «Aceptable» del AIAG, demostrado | Las dos a la vez |

**S5 con malas reales.** Las malas pasan una a una, en orden de su SHA-256, por el SPRT calibrado del requisito (p₀ = 0,5 %, p₁ = 2 %, a = 4,48, b = −5,18, tope en 523 con c = 5). Se informa, por método, la decisión y en qué mala se tomó, y se compara con la prueba fija (523, 5) sobre las primeras 523 malas del mismo orden. Esto solo informa: muestra cuántas malas ahorra el SPRT con datos reales y si llega a la misma decisión.

**Cómo se lee.** Si algún método cumple, el procedimiento de la guía quedó demostrado de punta a punta con datos reales, **para la tableta roja en el montaje de MANTA**. Si ninguno cumple, la guía igual se aplicó: el resultado es «no se demuestra», junto a la cota que sí se puede afirmar. Los dos resultados se publican. Ninguno dice nada de golillas.

**Cómputo.** En norea-node, mirando `nvidia-smi` antes y sin chocar con Ollama. La corrida va en segundo plano.

### Resultado de la corrida única (30 nov 2026)
Corrió una sola vez en norea (GTX 1060), del 30 nov a las 11:11 hasta las 17:01 (350 min), con `python experimentos/e14_tableta_roja.py`. Conteos iguales al pre-registro: 289 ajustan, 1.000 calibran y la prueba de 1.186 buenas y 586 malas. Ninguna de las 1.000 que calibran quedó sin medir, así que α' = `alfa_con_no_medidas(0,03, 0, 1.000)` = 2,71 % en los seis métodos. **Sin desviaciones del pre-registro.**

![Tableta roja: malas detectadas por defecto y las dos cotas contra su requisito](../figuras/tableta_roja.png)

| Método | Malas perdidas (de 586) | Cota unilateral 95 % de la no detección | Buenas retiradas (de 1.186) | Cota unilateral 95 % del falso rechazo | AUC | SPRT (requisito) | Prueba fija (523, 5) |
|---|---|---|---|---|---|---|---|
| Clásica (4 y 6 rasgos) | no aplica: su perfil mide 0 % de las que ajustan (la tableta no tiene agujero) | — | — | — | — | — | — |
| PatchCore propio | 522 | 91,1 % | 22 | 2,6 % | 0,840 | rechaza en la mala 4 | rechaza (466 perdidas) |
| PatchCore (anomalib) | 505 | 88,5 % | 28 | 3,2 % | 0,839 | rechaza en la 4 | rechaza (452) |
| PaDiM | 551 | 95,6 % | 29 | 3,3 % | 0,832 | rechaza en la 4 | rechaza (492) |
| AnomalyDINO | 460 | 81,3 % | 32 | 3,6 % | 0,928 | rechaza en la 4 | rechaza (411) |
| Dinomaly | 489 | 85,9 % | **19** | **2,3 %** | 0,898 | rechaza en la 6 | rechaza (437) |
| WinCLIP | 509 | 89,1 % | 24 | 2,8 % | 0,621 | rechaza en la 5 | rechaza (456) |

**Cómo se lee, con las reglas fijadas antes de abrir la prueba:**
1. **Falso rechazo ≤ 5 %: demostrado en los seis métodos.** Todos retiran 46 buenas o menos de 1.186; la peor cota unilateral es 3,6 %. Es la primera demostración del repo con datos reales y nunca vistos: la parte S4 de la guía funciona de punta a punta.
2. **No detección < 2 %: no se demuestra en ninguno.** Pierden de 460 a 551 malas; lo que sí se puede afirmar es la cota de cada uno (de 81 % a 96 %). Ninguno es «aceptable» del AIAG en la tableta roja.
3. **El SPRT ahorra casi todas las malas cuando el inspector es malo.** Con las malas en orden de su SHA-256, rechaza a los seis entre la mala 4 y la 6; la prueba fija llega a la misma decisión, pero tiene que revisar 523.
4. **Lo que falla es un solo defecto.** La protrusión es 524 de las 586 malas, y el mejor método detecta 68 (13 %). En los otros 5 defectos (62 malas), Dinomaly detecta el 95 % y AnomalyDINO el 94 %; Dinomaly encuentra 19 de 19 fragmentos y 10 de 10 malas con varias anomalías. Por qué la protrusión se escapa es **no verificado**: una hipótesis es que es un relieve chico que se pierde al reducir cada vista de unos 354 a 256 px.

**Observaciones (no son desviaciones: las reglas del ADR 0017 y del pre-registro se aplicaron tal cual):**
- PatchCore de anomalib no cupo en la memoria con las 289 que ajustan y se ajustó con una submuestra de 72, por la regla del ADR 0017.
- Dinomaly se cortó a las 2 h con lote 8, en el paso 3.919 de 5.000.
- WinCLIP usó sus frases de «washer», sin adaptarlas a la tableta, como pide el pre-registro. Eso explica en parte su AUC de 0,62.
- AnomalyDINO, que en e13 se quedó sin memoria, esta vez terminó (los errores de memoria se resolvieron bajando el lote, por la misma regla).

**Después, solo informa (pedido de Camilo, 30 nov): ¿importó el corte de 2 h?** Dinomaly se volvió a correr con sus 5.000 pasos, sin el corte (`--dinomaly-completo`, 1 dic, 193 min, lote 8). El resultado casi no cambia:

| Dinomaly | Pasos | Malas perdidas (de 586) | Cota no detección | Buenas retiradas | Cota falso rechazo | AUC | Protrusiones detectadas (de 524) |
|---|---|---|---|---|---|---|---|
| Cortado a las 2 h (la corrida que cuenta) | 3.919 | 489 | 85,9 % | 19 | 2,3 % | 0,898 | 38 |
| Completo (solo informa) | 5.000 | 482 | 84,8 % | 19 | 2,3 % | 0,898 | 44 |

El corte cuesta 7 malas de 586 y no cambia ninguna conclusión: el falso rechazo se sigue demostrando y la no detección sigue lejos del 2 %. La pérdida de entrenamiento ya estaba estable (0,0410 contra 0,0407). Esto no cambia el resultado pre-registrado; queda en `resultados/tableta_roja_*_dinomaly_completo.*`.

Resultados: `resultados/tableta_roja_metodos.csv`, `tableta_roja_puntajes.csv`, `tableta_roja_por_defecto.csv` y `tableta_roja.json`.

## 5. Qué entra en la v8
1. La ola 2 completa: #5, #6, #3 y #7 (el código está en `golillas/estadistica.py`), #32 y, al final, #15. El README queda sin «certificar», con el 149 como mínimo, con la curva OC y con S5 calibrado.
2. Rehacer C2a de la v7 con el SPRT calibrado, calculado de forma exacta.
3. La prueba de la tableta roja de la sección 4.
4. D3, el falso rechazo en golillas, espera a que la ola 4 tenga un finalista. La v8 no lo corre.

## Consecuencias
- README, glosario y ADR dejan de decir «certificar», salvo para nombrar la certificación formal ([#15](https://github.com/camilo-soto-villegas/inspeccion-golillas/issues/15)).
- Cada «con 95 % de confianza» dice si la cota es unilateral o bilateral.
- La prueba de la tableta roja usa unos 3 GB de disco en norea y unas horas de GPU (Dinomaly tardó 1,5 h en renuka-p); el tiempo exacto **no está verificado**.
