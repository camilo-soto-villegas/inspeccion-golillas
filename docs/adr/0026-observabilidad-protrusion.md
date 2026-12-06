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
*(Se completa después de correr, sin cambiar nada de lo de arriba. Las desviaciones se anotan con su razón.)*
