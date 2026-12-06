# Documentación · Inspección de golillas

Esta carpeta se lee en GitHub o se abre como bóveda de [Obsidian](https://obsidian.md) (abrir la carpeta `docs/`). Los enlaces son relativos, así que funcionan en los dos.

## Por dónde empezar
1. [Árbol de decisiones](arbol.md): el diseño completo en un diagrama, de lo general (N0) a cada técnica probada (N3).
2. [Glosario](glosario.md): los términos técnicos en una línea cada uno.
3. [Estado del arte](estado-del-arte.md): datasets, métodos, librerías y servicios para inspeccionar golillas, con sus licencias verificadas.
4. [Créditos y citas](creditos.md): el paper, el código y la licencia de cada método y dataset; para citar el repo, [CITATION.cff](../CITATION.cff).
5. Los registros de decisión (ADR), uno por decisión:

| ADR | Decisión | Evidencia clave |
|---|---|---|
| [0001](adr/0001-n0-objetivo.md) | N0 · objetivo, límites y criterio de éxito | metas y resultado final |
| [0002](adr/0002-n1-lenguaje.md) | N1 · Python + OpenCV | por restricciones (no medida) |
| [0003](adr/0003-n1-linea-base-matlab.md) | N1 · línea base: reglas del MATLAB original | 21/21 en sus fotos; 38 % de falsas en sintéticas |
| [0004](adr/0004-n1-enfoque.md) | N1 · visión clásica antes que redes (en revisión) | 6/6 contra 5/6 y 4/6 con ajuste justo (e09); en la prueba ciega, 31 % contra 67 % de PatchCore (e10) |
| [0005](adr/0005-datos-sinteticos.md) | datos: 21 reales + generador sintético | verdad exacta; límites sim2real |
| [0006](adr/0006-p1-preproceso.md) | P1 · dividir por el fondo | IoU medio 0,946 |
| [0007](adr/0007-p2-segmentacion.md) | P2 · Otsu | IoU 0,975 en 4 ms |
| [0008](adr/0008-p3-bordes.md) | P3 · bordes subpíxel por gradiente | dispersión 0,16 px |
| [0009](adr/0009-p4-medicion.md) | P4 · círculo por RANSAC | 0,26 px con defectos |
| [0010](adr/0010-p5-rasgos.md) | P5 · 4 rasgos de forma | AUC 0,998 sintético, 1,0 real |
| [0011](adr/0011-p6-decision.md) | P6 · Mahalanobis + Hotelling | 6/6 malas, 0/15 falsas |
| [0012](adr/0012-p7-linea.md) | P7 · encoder en la cinta | 100 % retiradas hasta 1.500 mm/s |
| [0013](adr/0013-datos-publicos.md) | datos públicos y prueba ciega | Edge Impulse: clásica 31 %, PatchCore 67 % (AUC 0,75 contra 0,95) |
| [0014](adr/0014-n1-v3-varios-montajes.md) | N1 v3 · varios montajes | ningún candidato cumple (e11) |
| [0015](adr/0015-n1-v4-opciones.md) | N1 v4 · umbral conformal | PatchCore 86/100 en Kaggle sin falsas; ningún candidato cumple (e12) |
| [0016](adr/0016-n1-v5-fotos-propias.md) | N1 v5 · un candidato fijado y 180 fotos propias (rechazada) | la v5 va con datasets públicos de varios tipos de golilla ([ADR 0017](adr/0017-n0-v2-estado-del-arte.md)) |
| [0017](adr/0017-n0-v2-estado-del-arte.md) | N0 v2 y N1 v5 · estado del arte: clásica contra IA en varios tipos de golilla (aceptada; e13: **ninguno cumple**) | 8 métodos y 2 tipos de MANTA que deciden; requisitos del AIAG MSA y la VDI 2632-3, fijados antes de bajar los sets de prueba |
| [0018](adr/0018-p0-alimentacion-encimadas.md) | P0 · alimentación y golillas encimadas, con una cámara lateral (propuesta) | catastro de alimentadores de la industria |
| [0019](adr/0019-v6-metodo-de-seleccion.md) | v6 · el embudo: elegir métodos y combinaciones sin probarlas todas (propuesta) | dominancia con McNemar y cota del oráculo (`scripts/combinaciones.py`, solo informa en MANTA) |
| [0020](adr/0020-regla-justificacion-de-valores.md) | Regla: cada valor lleva su justificación (aceptada) | [auditoría de 52 valores](valores.md) |
| [0021](adr/0021-v6-datos-sin-fotos-propias.md) | v6 · datos que deciden, sin fotos propias (propuesta) | ningún set público trae 149 malas por tipo; la MANTA completa trae las mismas malas y ~1.500 buenas nuevas por tipo |
| [0022](adr/0022-v7-certificar-con-pocas-malas.md) | v7 · validar un inspector con pocas malas (propuesta; el lenguaje «certificar» se corrige en el 0024) | ningún set público trae 149 malas por tipo; 3 herramientas finalistas: POD, SPRT y jerárquico |
| [0023](adr/0023-v7-preregistro-guia-por-datos.md) | v7 · la guía S1–S5 según los datos que hay, y su pre-registro (aceptada) | C1, C2a, C2b y C3 sobre los puntajes de e13; todo solo informa |
| [0024](adr/0024-v8-demostrar-cumplimiento-y-alcance.md) | v8 · qué es demostrar cumplimiento, el alcance con datos públicos y la prueba de la tableta roja de MANTA (aceptada) | 7 de 38 categorías de MANTA pasan las 149 malas; planes (n, c), SPRT calibrado; pre-registro antes de bajar |
| [0025](adr/0025-clasica-superficial.md) | v8 · clásica superficial: banda polar, top-hat, Gabor y referencia de buenas (#9) | en el sintético ve rayas, manchas y poros que la geométrica no ve |
| [0026](adr/0026-observabilidad-protrusion.md) | v8 · por qué se escapa la protrusión: observabilidad en la entrada de cada modelo (exploratorio, pre-registrado) | reglas fijadas antes de leer las máscaras |
| [0029](adr/0029-e13-v8-remedicion.md) | v8 · re-medición de e13 con el protocolo corregido, brazo de 1 vista e híbridos (pre-registrada) | re-medición, no prueba ciega nueva |

## Cómo está escrito cada ADR
Contexto → opciones → criterio (escrito en el script antes de ver el ranking) → tabla de resultados → decisión → revisiones, si el criterio o el código se corrigió. Cada gráfico sale de un script en `experimentos/`, y cada decisión queda también en `resultados/decisiones.json`.

## Figuras
Están en [figuras/](figuras/). Las genera `experimentos/`; no se editan a mano.
