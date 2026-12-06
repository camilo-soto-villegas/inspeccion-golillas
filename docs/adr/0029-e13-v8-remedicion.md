# ADR 0029 · e13 v8: la re-medición del estado del arte con el protocolo corregido, y los híbridos

**Estado:** aceptada (Camilo delegó el 6 dic 2026 terminar el proyecto «sin perder método científico»; se fija aquí, **antes de correr**) · **Fecha:** 2026-12-06 · **Nivel:** N1 · Corrige el protocolo del [ADR 0017](0017-n0-v2-estado-del-arte.md) según la auditoría ([#1](https://github.com/camilo-soto-villegas/inspeccion-golillas/issues/1), [#35](https://github.com/camilo-soto-villegas/inspeccion-golillas/issues/35)) · Cierra el diseño de [#8](https://github.com/camilo-soto-villegas/inspeccion-golillas/issues/8), [#14](https://github.com/camilo-soto-villegas/inspeccion-golillas/issues/14) y [#18](https://github.com/camilo-soto-villegas/inspeccion-golillas/issues/18)

## Contexto
La corrida de e13 de la v7 (ADR 0017) tenía errores de protocolo que encontró la auditoría: PatchCore y PaDiM sin semilla (#27), Dinomaly cortado a las 2 h a mitad de su calendario (#29, #18), un `try` que mezclaba fases (#20), solo la mediana de la latencia (#22), un α sin corregir por las buenas no medidas (#7) y una limpieza de máscara que tapaba perforaciones (#26). Todo eso ya está arreglado en `main`. Además hay métodos nuevos: la clásica superficial (#9, [ADR 0025](0025-clasica-superficial.md)), el detector de forma global y la fusión de detectores ([ADR 0027](0027-fusion-y-forma.md)), diseñados **solo con el sintético**.

## Qué es esta corrida y qué no
**Es una re-medición, no una prueba ciega nueva.** Usa las mismas particiones selladas de MANTA Tiny (golilla roja y amarillo-verde), y su prueba ya se abrió en la v7. Por eso:
- La tabla de la v7 queda publicada tal cual (`resultados/e13_metodos.csv`) y la v8 va al lado, con sufijo `_v8`.
- Ningún parámetro de ningún método se ajusta después de ver la prueba. Los métodos nuevos se fijaron con el sintético antes de este ADR.
- Si un método nuevo «cumple», eso **no** es una demostración: la prueba se usó para comparar en la v7. Lo que sí vale es comparar métodos bajo el mismo protocolo.

## Qué se corre
1. **Corrida principal, 5 vistas:** `python experimentos/e13_estado_del_arte.py --sufijo _v8 --semillas 0,1,2`. Los 8 métodos de la v7 más `superficial` y `forma`. Los que tienen azar o entrenamiento se repiten con las semillas 1 y 2 (solo informan; la decisión sale de la semilla 0).
2. **Brazo de 1 vista (#8):** `--sufijo _v8_1vista --vistas 1`, solo con los métodos de IA (con 1 vista usan la vista de arriba que elige la clásica). Las clásicas no tienen brazo de 5 vistas: su perfil mide solo la vista de arriba (en las vistas laterales el anillo no se segmenta); se informa así, como una limitación de la familia y no como un resultado.
3. **Híbridos (#14), sin reentrenar**, con `golillas.fusion` sobre los puntajes guardados de las que calibran y de la prueba. Bonferroni conformal: cada componente con su umbral a α'/K; se retira si **cualquiera** lo supera o no mide. Se fijan ahora dos:
   - **Híbrido clásico:** `clasica_v3_6` + `superficial` (todo en CPU).
   - **Híbrido completo:** `clasica_v3_6` + `superficial` + `dinomaly`.
   Latencia del híbrido: la suma de las medianas de sus componentes (en serie) y, para el completo, también el máximo (en paralelo).

## Reglas
- **Umbral:** conformal partido con α' = `alfa_con_no_medidas(0,03, no medidas, n que calibran)`, como en e14. Con 289 que calibran y ninguna sin medir, α' ≈ 2,0 %. Para comparar con la v7 se informa también el umbral con α = 3 % sin corregir (columna aparte, **solo informa**).
- **Elección (ADR 0017, sin cambios):** en cada golilla, no detección ≤ 2 % y falso rechazo ≤ 5 % («aceptable» del AIAG) y ≤ 100 ms por pieza en CPU (mediana); gana la mayor detección media. Los híbridos se juzgan con la misma regla, con su latencia en serie.
- **Semillas (#18):** media y rango de sensibilidad, falso rechazo y AUC entre las 3 semillas.
- **Tableta roja (exploratorio, ADR 0026):** `forma` sola y fusionada con el Dinomaly sin recorte de e15 (puntajes de calibra y prueba ya guardados). Se informa la detección de protrusiones. No cambia el ADR 0024.

## Cómo se lee
- Si un método o híbrido cumple en las dos golillas, se informa como «cumple en la re-medición» y se recomienda **validarlo en una prueba nueva**; no se escribe que «demuestra».
- Si ninguno cumple, el hallazgo de la v7 se mantiene con el protocolo corregido.
- Las diferencias entre v7 y v8 por método se informan en una tabla, con su causa cuando se conoce (semilla, pasos, α').

## Cómputo
En norea-node, después de e15 parte B y mirando `nvidia-smi`. Antes, `--humo --sufijo _v8` (no toca la prueba). Estimado: 6 a 8 h por la corrida de 5 vistas con una semilla, unas 14 h más por las semillas 1 y 2, y unas 7 h por el brazo de 1 vista (**no verificado**).

## Resultado
*(Se completa después de correr, sin cambiar lo de arriba. Las desviaciones se anotan con su razón.)*

**Tableta roja (exploratorio, 6 dic).** Corrió antes que e13: `forma` sola detecta 251 de 524 protrusiones y 277 de 586 malas, retirando 23 de 1.186 buenas; fusionada con Dinomaly sin recorte o con AnomalyDINO a 350 px detecta menos protrusiones (121 y 131), porque la fusión le deja a cada componente la mitad del α. Tabla y lectura en el [ADR 0026](0026-observabilidad-protrusion.md), sección H3. No cambia el ADR 0024.

**Humo (6 dic).** El primer humo en CPU murió por memoria RAM del servidor al llegar a Dinomaly (corría en paralelo con e15). Se repitió en la GPU, ya sin e15: `--humo --sufijo _v8 --semillas 0,1` (64 min) y `--humo --sufijo _v8_1vista --vistas 1` (4 min), los dos completos y sin errores, con α', p95 y p99 en las tablas y el calendario de Dinomaly terminado. La corrida principal partió el 6 dic a las 09:19 en el commit `2643ac9`, sin cambios locales. **Interrupción:** a los 5 min se detuvo para reiniciar el servidor (12 días encendido, swap en uso; pedido de Camilo), antes de escribir ningún resultado; alcanzó a imprimir las 4 clásicas de la golilla roja, que son deterministas y no tienen nada que elegir. Se relanzó igual, mismo commit y comando, a las 09:26 (`e13_v8_interrumpida.log` queda en el servidor).
