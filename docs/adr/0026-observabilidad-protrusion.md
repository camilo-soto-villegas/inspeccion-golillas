# ADR 0026 · Por qué se escapa la protrusión: observabilidad en la entrada de cada modelo (exploratorio)

**Estado:** aceptada; Camilo aprobó en el chat el 6 dic 2026 leer las máscaras de la prueba como uso exploratorio ([#10](https://github.com/camilo-soto-villegas/inspeccion-golillas/issues/10)) · **Fecha:** 2026-12-06 · **Nivel:** N2 (diagnóstico) · No cambia el resultado pre-registrado del [ADR 0024](0024-v8-demostrar-cumplimiento-y-alcance.md), sección 4 · Las reglas de lectura de este ADR se fijan **en este commit, antes de leer ninguna máscara**

## Contexto
En la corrida única de la tableta roja (ADR 0024, sección 4) la protrusión es 524 de las 586 malas y el mejor método detecta el 13 %; en los otros 5 defectos Dinomaly detecta el 95 %. Hay que saber si la protrusión **se ve** en lo que recibe cada modelo antes de culpar al algoritmo.

Cada modelo reescala la vista otra vez con su pre-procesador por defecto (anomalib 2.7.1): AnomalyDINO a 252 × 252, WinCLIP a 240 × 240, Dinomaly a 448 × 448 y luego un **recorte central** de 392 × 392, y el PatchCore propio a 224 × 224. Eso deja dos hipótesis, que no se excluyen:

- **H1 · Tamaño.** La protrusión es un relieve chico que, en la vista de 256 px (reducida desde ~354 px), queda por debajo de una celda de la red: un parche de 14 × 14 px en DINOv2 o una celda de 8 × 8 px en la capa 2 de las CNN.
- **H2 · Recorte.** La protrusión está en el contorno de la tableta, cerca del borde de la vista, y el recorte central de Dinomaly la saca de la imagen.

## Qué es exploratorio y qué no
La prueba sellada de la tableta ya se abrió una vez (e14). **Nada de lo que sigue es una demostración** ni cambia la tabla del ADR 0024: solo explica. Las máscaras y las imágenes de la prueba se leen para medir los defectos, no para elegir un método ni un umbral. Ningún resultado de este ADR se puede presentar como «el método X cumple».

## A. Geometría de cada defecto (solo máscaras y contraste)
Para cada mala de la prueba de la tableta (586) y de las golillas de MANTA Tiny (74 + 72), y para cada una de sus 5 vistas con defecto:
1. Área de la máscara en px de la vista original y en la vista de 256 px (máscara reducida con `INTER_AREA`, área = suma de la fracción cubierta).
2. Por método: el área que queda **dentro** de la entrada del modelo después de su pre-procesador (reescalado y recorte), la fracción del defecto que sobrevive al recorte y el área en **celdas** (px² de la entrada / lado² de la celda: 8 px para PatchCore, PaDiM y el PatchCore propio; 14 px para AnomalyDINO y Dinomaly; 16 px para WinCLIP).
3. Contraste a 256 px: |media del gris dentro de la máscara − media del anillo de 5 px que la rodea|, en niveles de gris (0–255).

**Reglas de lectura, fijadas ahora:**

| Hipótesis | Se apoya si | Se descarta si |
|---|---|---|
| H1 · Tamaño | ≥ 50 % de las vistas con protrusión tienen **menos de 1 celda** en la entrada de AnomalyDINO **y** de Dinomaly, y < 20 % de las vistas de los otros 5 defectos | < 20 % de las vistas con protrusión tienen menos de 1 celda en esos dos métodos |
| H2 · Recorte | ≥ 25 % de las vistas con protrusión pierden más de la mitad de su área en el recorte de Dinomaly | < 10 % las pierden |

Entre los dos umbrales, la hipótesis queda **sin decidir**. El contraste solo se informa (mediana por defecto), sin regla.

**Cruce con lo que ya corrió (solo informa).** Con los puntajes por vista de e14 (`resultados/tableta_roja_puntajes.csv`), la fracción de vistas con protrusión que cada método marca sobre su umbral, por tercil de área en su entrada. Si H1 es cierta, la detección debería subir con el tercil.

## B. Resolución: la misma prueba a la resolución de origen (exploratorio)
Para separar «no se ve» de «el método no la distingue», AnomalyDINO (sin entrenamiento, el mejor AUC de la tableta: 0,928) se vuelve a correr con **la vista sin reducir** (~354 px) y su pre-procesador a **350 × 350** (múltiplo de 14), con todo lo demás igual que en e14: las mismas 289 que ajustan, las mismas 1.000 que calibran, α' = 2,71 %, `golillas.decision.estados`. Se compara con su fila de e14 (252 px).

Dinomaly se vuelve a correr **sin el recorte** (448 × 448 desde la vista sin reducir, recorte = 448), con 5.000 pasos y semilla 0. Así se mide H1 y H2 a la vez para el método que más detecta en los otros defectos.

**Regla, fijada ahora, para cada uno de los dos métodos:**
- La resolución o el recorte **explican** la pérdida si la detección de protrusiones sube a más del doble **y** en 10 puntos porcentuales o más respecto de su fila de e14.
- **No la explican** si sube menos de 5 puntos.
- Entre medio, sin decidir.

Se informan también los otros 5 defectos y el falso rechazo. Esto **no demuestra** nada sobre la tableta: la prueba ya se vio. Una demostración pediría otra prueba sellada nunca vista (por ejemplo otra categoría de MANTA con ≥ 149 malas), con un pre-registro nuevo.

## Cómputo
En norea-node, mirando `nvidia-smi` antes. La parte A es solo CPU. La parte B corre en segundo plano; los resultados van a `resultados/e15_*` y no tocan los de e14.

## Resultado
### Parte A (6 dic 2026, `python experimentos/e15_observabilidad.py --geometria`, 24 s en norea)
Se midieron 2.810 vistas con defecto de la tableta y 579 de las golillas (`resultados/e15_geometria.csv`, `e15_geometria.json`, `e15_cruce.csv`).

| Defecto (tableta) | Vistas | Área mediana a 256 px | Celdas en AnomalyDINO | Celdas en Dinomaly | Contraste (gris) |
|---|---|---|---|---|---|
| protrusion | 2.620 (las 5 vistas de cada una de las 524) | **39.105 px² (60 % de la vista)** | 193 | 606 | 68 |
| fragmentation | 64 | 914 | 4,5 | 14 | 104 |
| scratch | 50 | 2.028 | 10 | 32 | 17 |
| multi_anomalies | 40 | 1.685 | 8,3 | 26 | 21 |
| stain | 31 | 642 | 3,2 | 10 | 17 |
| indentation | 5 | 857 | 4,2 | 13 | 2 |

**Lectura con las reglas fijadas:**
- **H1 · Tamaño: «se descarta» por la regla, pero la regla no se puede aplicar a la protrusión (desviación).** Ninguna vista con protrusión queda bajo 1 celda: la máscara cubre en promedio el 60 % de la vista. Al comparar la máscara con la silueta de la tableta (Otsu), el IoU mediano es **0,97** (p10 = 0,95) en las 2.620 vistas, y de 0,01 a 0,06 en los otros defectos. **MANTA anota la protrusión como la tableta entera**, en sus 5 vistas: la máscara no localiza el defecto, así que no sirve para medir su tamaño. La regla de H1 supuso que la máscara marca el defecto, y para la protrusión eso no se cumple. H1 queda **sin poder decidirse con las máscaras**; la parte B la prueba por otro camino.
- **H2 · Recorte: se descarta.** Ninguna vista con protrusión pierde más de la mitad de su área en el recorte de Dinomaly (la mediana conserva el 99 %): la tableta entera cabe en el recorte central.
- **Lo que sí muestra:** la protrusión no es un detalle chico que se pierde, sino una anomalía que MANTA atribuye a **toda la pieza**. Los métodos por parches comparan cada trozo de la imagen con trozos de buenas; un cambio de forma global puede dejar cada trozo con aspecto normal. Esa es una hipótesis nueva (**H3 · Forma global**, no verificada) que se prueba con el detector de forma del [ADR 0027](0027-fusion-y-forma.md), según el [ADR 0029](0029-e13-v8-remedicion.md).
- **Cruce con e14 (solo informa):** en la protrusión, cada método marca del 1 % al 8 % de las vistas, sin relación con el tercil de área (que aquí es el tamaño de la tableta, no del defecto). En los otros 5 defectos la detección sí sube con el tamaño: AnomalyDINO marca el 72 % de las vistas del tercil chico y el 89 % del grande.

**Golillas (mismo análisis, solo informa).** En las golillas las máscaras sí localizan el defecto. Solo el 1 % (Dinomaly) al 7 % (AnomalyDINO) de las 579 vistas con defecto quedan bajo 1 celda: casi todos los defectos son **observables** en la entrada de cada modelo. Donde la detección cae, lo que pesa es el contraste más que el tamaño: en la golilla amarillo-verde Dinomaly marca entre 0 % y 15 % de las vistas con raya (de 3,6 a 22 celdas, contraste mediano 17), y la mancha pasa de 18 % en el tercil chico a 100 % en el grande. Esta es la columna «observable en la entrada del modelo» que pedía [#10](https://github.com/camilo-soto-villegas/inspeccion-golillas/issues/10).

### Parte B (6 dic 2026, `python experimentos/e15_observabilidad.py --resolucion`, GTX 1060 de norea)
Resultados en `resultados/e15_resolucion_{metodos,por_defecto,puntajes,calibra}.csv` y `e15_resolucion.json`.

| Método | Entrada | Protrusiones detectadas | e14 | Lectura (regla fijada) | Otros 5 defectos | Buenas retiradas | AUC |
|---|---|---|---|---|---|---|---|
| AnomalyDINO | 350 × 350, sin reducir | **70/524 (13,4 %)** | 68/524 (13,0 %) | **no explica** (+0,4 puntos) | 59/62 (e14: 58/62) | 29/1.186 (e14: 32) | 0,924 (e14: 0,928) |
| Dinomaly | 448 × 448, sin recorte | **43/524 (8,2 %)** | 38/524 (7,3 %) | **no explica** (+1,0 punto) | 56/62 (e14: 59/62) | 22/1.186 (e14: 19) | 0,915 (e14: 0,898) |

**Desviación (AnomalyDINO).** A 350 px el banco de memoria no cupo en la GPU al puntuar las que calibran; por la regla del ADR 0017 (la misma de e14) se ajustó con una submuestra de **144 de las 289** que ajustan (semilla 0). En e14, a 252 px, cupieron las 289. La comparación cambia entonces dos cosas a la vez: la resolución y el tamaño del banco. Un banco con la mitad de las buenas tiende a dar puntajes más altos a las piezas normales, y no a esconder anomalías, así que no hay razón para pensar que tape un efecto de la resolución (razonamiento, **no verificado** con una corrida a 289); queda anotado.

**Desviación (Dinomaly).** Sin el recorte, a 448 px, no cupo el lote de 32 que pide anomalib ni el de 8 de e14: la regla de memoria lo bajó a **4**. Dio sus 5.000 pasos completos, con el calendario terminado (`calendario_completo`: sí, tasa final 2e-4), en 153 min. La fila de e14 se cortó a los 3.919 pasos; el control de e14 con los 5.000 pasos (solo informa) detectó **44** protrusiones, igual que aquí. Contra cualquiera de las dos referencias, quitar el recorte no cambia la protrusión.

**Lectura.** Con la vista sin reducir (1,4 veces más resolución por lado que en e14: 350 contra 252 px, o 1,9 veces más píxeles), AnomalyDINO detecta las mismas protrusiones. La resolución **no explica** la pérdida en el método sin entrenamiento con mejor AUC, lo que concuerda con la parte A: la protrusión no es un detalle chico que se pierde al reducir. Lo mismo vale para Dinomaly sin recorte: con la tableta entera y 448 px, detecta 43 protrusiones, contra 38 en e14 y 44 en su control de 5.000 pasos.

**Conclusión de la parte B:** ni la resolución ni el recorte explican la pérdida, en los dos métodos y con la regla fijada antes de correr. Junto con la parte A, la explicación que queda es que la protrusión **sí se ve**, pero los métodos por parches no la distinguen.

### H3 · Forma global (exploratorio, formada después de leer las máscaras)
El ADR 0029 fijó, antes de correr, medir el detector de forma del [ADR 0027](0027-fusion-y-forma.md) en la tableta, solo y fusionado con los dos métodos de la parte B. `forma` mira solo la silueta de cada vista (15 números de forma, sin textura) y se diseñó con golillas sintéticas, sin ver la tableta. Se ajustó con las mismas 289 buenas y se calibró con las mismas 1.000 (`python experimentos/e17_hibridos.py --tableta-forma` y `--tableta`; `resultados/e17_tableta*.csv`).

| Detector | Protrusiones | Otros 5 defectos | Malas detectadas | Buenas retiradas | α' por componente |
|---|---|---|---|---|---|
| Mejor método de e14 (AnomalyDINO) | 68/524 (13 %) | 58/62 | 126/586 | 32/1.186 | 2,71 % |
| `forma` sola | **251/524 (48 %)** | 26/62 | **277/586** | 23/1.186 | 2,71 % |
| `forma` + Dinomaly sin recorte | 121/524 (23 %) | 55/62 | 176/586 | 22/1.186 | 1,35 % cada uno |
| `forma` + AnomalyDINO a 350 px | 131/524 (25 %) | 58/62 | 189/586 | 31/1.186 | 1,35 % cada uno |

1. **Un detector que solo mira la silueta encuentra 3,7 veces más protrusiones que el mejor método de IA** (AUC de `forma` en la protrusión: 0,953). Eso apoya H3: la protrusión es un cambio de **forma global** que los métodos por parches no ven, porque cada trozo de la imagen sigue pareciendo normal.
2. **Fusionar empeora la protrusión.** La fusión Bonferroni le da a cada componente la mitad del α (1,35 %): el umbral de `forma` sube y deja de marcar la mitad de las protrusiones (146 disparos contra 300). La IA recupera los otros 5 defectos (de 26 a 55 y 58 de 62), pero no compensa. Con un solo defecto dominante, repartir el α entre detectores cuesta más de lo que suma.
3. **Ninguno se acerca a demostrar el 2 %:** el mejor pierde 309 de 586 malas.

**Hasta dónde llega.** H3 se formuló después de ver las máscaras de la prueba, y la prueba ya se había abierto en e14: esto **sugiere**, no demuestra. Confirmarlo pediría otra prueba sellada nunca vista (por ejemplo otra categoría de MANTA con 149 malas o más de un defecto de forma) y un pre-registro nuevo que fije `forma` y su umbral antes de abrirla. No se corre aquí.

