# ADR 0025 · La clásica superficial: banda polar del anillo, top-hat, Gabor y referencia de buenas

**Estado:** aceptada como método candidato; **sin evaluar todavía en MANTA** ([#9](https://github.com/camilo-soto-villegas/inspeccion-golillas/issues/9) queda abierto hasta esa corrida) · **Fecha:** 2026-12-06 · **Módulos:** `golillas/metodos/superficial.py`, `golillas/sintetico.py` · Usa el banco del [ADR 0005](0005-datos-sinteticos.md) (sección del 6 dic) y la interfaz del [ADR 0017](0017-n0-v2-estado-del-arte.md)

## Contexto
La «visión clásica» de e13 eran 4 o 6 rasgos de forma. Frente a seis métodos de IA eso no representa a la visión clásica: casi no ve rayas, manchas ni cambios de textura, que son buena parte de lo que pierde en MANTA (`docs/figuras/e13_perdidas_*.png`). Además el banco sintético solo tenía defectos de forma, así que los rasgos se habían elegido a favor de la forma (#33).

## Decisión
Un método nuevo, `superficial`, con la interfaz de los demás (`ajustar(buenas)`, `puntajes_vistas`, `una_pieza`; sin medir = ∞). Se registra en `METODOS` con familia «clasica», así que e13 lo corre con el perfil del tipo y su regla «mide ≥ 90 %».

| Paso | Qué hace | Para qué |
|---|---|---|
| 1. Círculos | Segmenta como la geométrica (preproceso y segmentación de `calibracion.json`) y toma centro y radio del relleno y del agujero | Saber dónde está el anillo |
| 2. Banda polar | Desenrolla el anillo en 24 × 360 muestras: el radio va de 0 a 1 entre el círculo interior y el exterior (se mira de 0,15 a 0,85) | Una raya o una mancha pasan a ser un detalle de una banda; el tamaño y la excentricidad no importan |
| 3. Luz | Resta un pasabajos en el ángulo (σ = 24 muestras) | La luz cambia suave con el ángulo; el defecto no |
| 4. Respuestas | Top-hat y black-hat de 5 y 13 px (manchas, poros: multiescala), 4 filtros de Gabor (0°, 45°, 90°, 135°; rayas) y el desvío del detalle | Una respuesta por tipo de defecto |
| 5. Referencia | Media y desviación de cada respuesta por fila radial, sobre todos los ángulos de todas las buenas que ajustan | La pieza gira libre, así que no hay alineación angular: la «referencia alineada» es por radio, no por píxel |
| 6. Puntaje | Máximo del z suavizado de cada respuesta, estandarizado con la distribución de ese máximo en las buenas; la pieza toma el mayor | Más alto = más raro |

Solo se aprende de buenas. Por defecto mira la vista de arriba del perfil, como la geométrica; `Superficial(perfil, todas_las_vistas=True)` puntúa las 5 vistas de MANTA con la polaridad y escala de cada una (no se probó: el sintético tiene una vista).

## Parámetros y cómo se fijaron
Se fijaron por diseño antes de ver números (tamaños de kernel según el ancho de raya y de mancha del generador, σ de la luz según el largo de las manchas de luz) y se revisaron con las semillas 21 y 22, que no se usan abajo. No hubo búsqueda: no se cambió ningún parámetro después de ver el AUC por familia. Los parámetros no se ajustaron con MANTA ni con ninguna prueba sellada.

## Resultados sintéticos (no son MANTA)
**Todo lo de esta sección sale del generador sintético.** Vistas de 256 × 256 recortadas alrededor de la golilla (el tamaño de MANTA Tiny), ajuste con 150 buenas (semilla 31), prueba con 200 buenas (semilla 32) y 100 malas por familia (semilla 33), `severidad = 1` y también 0,5. Geométrica = `clasica_v3_6` con el mismo perfil y las mismas buenas. AUC con IC95 por bootstrap (`golillas.metricas.auc_ic`); una pieza sin medir puntúa ∞, como en e13.

| Familia | Geométrica | Superficial | Sin medir (geom. / sup.) |
|---|---|---|---|
| raya_fina | 0,598 [0,529–0,664] | **0,993** [0,981–0,999] | 0 / 0 |
| mancha | 0,607 [0,543–0,677] | **0,992** [0,979–0,999] | 0 / 0 |
| perforacion | 0,788 [0,738–0,839] | **0,994** [0,981–1,000] | 1 / 0 |
| brillo_especular | 0,863 [0,811–0,911] | **0,995** [0,985–1,000] | 2 / 1 |
| rebaba_borde | **0,965** [0,942–0,982] | 0,537 [0,470–0,609] | 1 / 0 |
| borde_interior | **0,995** [0,985–1,000] | 0,768 [0,701–0,825] | 0 / 0 |
| agujero_descentrado | **0,995** [0,985–1,000] | 0,483 [0,420–0,546] | 0 / 0 |
| deformada | 0,997 [0,990–1,000] | 0,997 [0,989–1,000] | 69 / 63 |
| corte_radial | 0,995 [0,985–1,000] | 0,994 [0,983–1,000] | 18 / 18 |
| muesca_exterior | 0,995 [0,985–1,000] | 0,994 [0,982–1,000] | 0 / 0 |
| mordida_exterior | 0,995 [0,985–1,000] | 0,992 [0,979–1,000] | 1 / 1 |

Con `severidad = 0,5` (contraste a la mitad, poro de la mitad del área) la ventaja se mantiene: raya_fina 0,584 → **0,945**, mancha 0,583 → **0,915**, perforación 0,630 → 0,994, brillo 0,663 → **0,993**; en rebaba la geométrica baja a 0,839 y la superficial queda en 0,537. Con 0,25 (semillas de desarrollo) raya_fina y mancha de la superficial caen a ≈ 0,7: ahí queda el límite.

Lectura:
- **Lo que ve la superficial y la geométrica no:** rayas, manchas y brillo (la geométrica queda entre 0,6 y 0,86) y el poro (0,79 contra 0,99). Es lo esperado: son los defectos que el banco de forma no tenía.
- **Lo que ve la geométrica y la superficial no:** rebaba, borde interior y agujero descentrado, que no cambian la textura. Son complementarias, no una reemplaza a la otra; ninguna cubre todo.
- **En las familias de forma grandes (deformada, corte radial, muesca, mordida) la superficial «empata» por un artefacto,** no porque lea textura: la pieza deforma o corta la máscara, los círculos salen corridos y la banda cae sobre el papel, o directamente no se mide (∞: 63 de 100 en deformada). Esos AUC no son evidencia de que vea esos defectos; solo muestran que una pieza con la forma rota igual se retira.
- Las rayas finas son de la golilla buena también (35 % de las sintéticas, contraste 10–30): la superficial las deja pasar y detecta las de contraste y largo mayores. Con rayas de buenas más intensas, el falso rechazo subiría.
- Una buena de 200 no se mide con ninguno de los dos métodos y cuenta como retirada.

## Velocidad
Mediana de 100 vistas sintéticas de 256 × 256, un hilo, CPU del MacBook (no es la del servidor): **superficial 4,2 ms por vista** (p95 4,6 ms) contra 9,2 ms de la geométrica; el objetivo era < 100 ms. La prueba `test_menos_de_100_ms_por_vista` (marcada `lento`) lo vigila. Las 5 vistas costarían ≈ 21 ms.

## Lo que no se sabe
- **Nada de esto vale todavía para MANTA.** El generador solo trae una tonalidad de metal con grano; las fotos reales traen reflejos, óxido y texturas que no están aquí. El orquestador lo evalúa una vez en el servidor, con el protocolo de e13 y por defecto; ese resultado decide si se adopta, y #9 sigue abierto hasta entonces.
- La segmentación (Otsu sobre `fondo_div`) es la de la geométrica: si falla en una vista de MANTA, la superficial también (∞, no evaluable).
- La banda supone círculos; una golilla muy ovalada o con el agujero mal segmentado corre la banda.
- En `todas_las_vistas` una vista que no segmenta deja a la pieza no evaluable (regla de #2): conviene probarla en MANTA antes de usarla.

## Reproducir
Con el banco del ADR 0005: `perfil` con 150 buenas (`sintetico.generar(31·100000 + i, "ninguno")`, recorte de 256 × 256 centrado en `(cx, cy)`), `Superficial(perfil).ajustar(...)`, buenas de prueba con la semilla 32 y malas con la 33 (`generar(33·100000 + i, defecto, severidad=...)`).

Volver al [árbol](../arbol.md).
