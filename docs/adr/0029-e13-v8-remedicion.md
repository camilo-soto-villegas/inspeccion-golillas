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

**Corrida principal, 5 vistas (terminó el 6 dic a las 20:31, salida 0, 665 min).** **Ninguno cumple** en las dos golillas: el hallazgo de la v7 se mantiene con el protocolo corregido (`resultados/e13_metodos_v8.csv`, `DECISIÓN enfoque_v5_v8: ninguno`). Todos quedan «inaceptable» del AIAG en las dos golillas, y también con α = 3 % sin corregir. La tabla v7 → v8 está en `resultados/e18_v7_vs_v8.csv` (`experimentos/e18_v7_v8.py`); antes de calcular nada, rehace el umbral α' y la decisión de e13 pieza por pieza y exige que calcen (calzan en las 20 filas).

| Método | Roja v7 → v8 (detecta / falsas, de 74 y 148) | Amarillo-verde v7 → v8 (de 72 y 144) | ms CPU v8 (mediana) |
|---|---|---|---|
| clasica_v3_6 | 37/4 → 38/3 | 27/4 → 26/1 | 13 |
| superficial (nueva) | — → 43/5 | — → 26/1 | 3 |
| forma (nueva) | — → 35/1 | — → 28/8 | 5 |
| patchcore_propio | 54/5 → 51/3 | 44/4 → 37/2 | 260 |
| patchcore | 63/6 → 57/2 | 43/6 → 37/4 | 2.835 |
| padim | 47/5 → 36/1 | 31/5 → 22/2 | 193 |
| anomalydino | sin medir → 65/0 | sin medir → 58/4 | sin medir (ver abajo) |
| dinomaly | 70/5 → 69/4 | 54/4 → 50/0 | 4.535 |
| winclip | 52/3 → 49/3 | 49/10 → 47/7 | 11.391 |

Causas de las diferencias, cuando se conocen:
- **α'.** Con 289 que calibran, α' = 1,99 % (roja) y 2,00 % (amarillo-verde) en vez de 3 %: el umbral sube y todos detectan algo menos. Con α = 3 % (solo informa), la v8 vuelve a los números de la v7 en los métodos deterministas (patchcore_propio 54 y 44, dinomaly 70 y 54, winclip 52 y 49).
- **Semilla (#27).** PaDiM y PatchCore no tenían semilla en la v7; con α = 3 % la v8 da 41 y 29 (PaDiM) y 62 y 42 (PatchCore), dentro de la variación entre semillas de abajo.
- **AnomalyDINO no tenía resultados en la v7.** Su latencia en GPU se quedaba sin memoria (pide ~2,8 GB por pieza en la GTX 1060) y el `try` que mezclaba fases (#20) botaba también la detección. En la v8 la detección quedó medida (la mejor sin entrenamiento: AUC 0,985 y 0,960), pero el mismo error de GPU dejó **sin latencia de CPU** (`error_latencia`). Desviación: se corrigió en `c677b2b` (la GPU solo informa; su falta de memoria ya no impide medir la CPU) y la latencia de CPU de AnomalyDINO se mide aparte, con `--metodos anomalydino` (corrida parcial, que no guarda decisión), después del brazo de 1 vista. No puede cambiar la decisión: con 9 de 74 y 14 de 72 malas sin detectar ya es «inaceptable».

**Semillas (#18), sensibilidad mín.–máx. entre 0, 1 y 2.** Roja: patchcore_propio 69–77 %, patchcore 73–77 %, padim 49–54 %, dinomaly 93 % (las tres iguales), anomalydino 88 % (determinista). Amarillo-verde: patchcore_propio 51–54 %, patchcore 47–58 %, padim 31–38 %, dinomaly 65–71 %, anomalydino 81 %. El falso rechazo varía entre 0 y 4,9 %. Ninguna semilla hace «aceptable» a ningún método (`resultados/e13_semillas_resumen_v8.csv`).

**Híbridos (#14, `resultados/e17_hibridos_v8.csv`).** Ninguno cumple. Clásico (clasica_v3_6 + superficial, 16 ms en serie): 44/74 con 2 falsas y 27/72 con 1. Completo (+ dinomaly, 4,6 s en serie y 4,5 s en paralelo): 60/74 con 2 y 30/72 con 0. El completo detecta **menos** que Dinomaly solo en la amarillo-verde (30 contra 50), porque Bonferroni le deja a cada componente α'/3 y sube su umbral; fusionar no compensa ese costo aquí.

**Línea simulada (e16, `resultados/e16_sistema_v8.csv`, encoder).** Velocidad máxima de cinta sin pérdidas de plazo ni de capacidad **en las dos golillas**, con 1 y 4 trabajadores: las clásicas, superficial y forma, 1.000 mm/s; padim, 250 y 1.000; patchcore_propio, 250 y 500; patchcore, ninguna con 1 (en la amarillo-verde) y 50 con 4; dinomaly, ninguna con 1 y 25 con 4 (su p95 en la roja no alcanza el plazo a 50 mm/s); winclip, ninguna. AnomalyDINO queda fuera: su latencia con 5 vistas no se pudo medir (ver abajo).

**Desviación del pre-registro:** e13 no escribió la columna con α = 3 % sin corregir que pedía la sección Reglas. Se calculó después en e18 con los puntajes guardados, sin elegir nada, y con la verificación de arriba.

**Brazo de 1 vista (#8, terminó el 6 dic a las 23:34, `resultados/e13_metodos_v8_1vista.csv`).** **Ninguno cumple**: los 6 métodos de IA quedan «inaceptable» en las dos golillas. Con 1 vista detectan menos que con 5 y son entre 3,5 y 12 veces más rápidos (mediana de CPU):

| Método (1 vista) | Roja (de 74 y 148) | Amarillo-verde (de 72 y 144) | ms CPU (roja / amarillo-verde) |
|---|---|---|---|
| patchcore_propio | 48/6 | 25/0 | 22 / 22 |
| padim | 36/3 | 33/2 | 53 / 55 |
| anomalydino | 49/2 | 41/1 | 249 / 234 |
| patchcore | 49/3 | 29/3 | 503 / 540 |
| dinomaly | 51/4 | 35/1 | 865 / 916 |
| winclip | 33/2 | 35/6 | 2.174 / 2.063 |

Los que caben en 100 ms (patchcore_propio y padim) detectan entre 25 y 48 de 72–74 malas: la vista de arriba sola no alcanza. **Desviación:** el ajuste de Dinomaly en la golilla roja falló por la GPU (`CUBLAS_STATUS_ALLOC_FAILED`, `ERROR_AJUSTE`), una falla de infraestructura y no de configuración. Se repitió igual, con `--sufijo _v8_1vista_dinomaly --vistas 1 --metodos dinomaly` (7 dic, 311 min, corrida parcial que no guarda decisión), y la tabla usa esa corrida en las dos golillas; en la amarillo-verde repite la detección de la primera (35/72) con latencia parecida (916 contra 846 ms). Híbridos de 1 vista (`resultados/e17_hibridos_v8_1vista.csv`, `--reemplaza dinomaly=_v8_1vista_dinomaly`): clásico igual que con 5 vistas (44/74 y 27/72, 16 ms); completo 51/74 con 2 falsas y 27/72 con 0, 881 y 932 ms en serie. Ninguno cumple.

**Latencia de CPU de AnomalyDINO: no medible en el servidor.** Con la corrección de `c677b2b`, la corrida parcial `--sufijo _v8_lat_anomalydino --metodos anomalydino` llega a medir la CPU, pero el kernel la mata por falta de RAM al procesar una pieza de 5 vistas (proceso de 4,2 GB; el servidor tiene 8 GB). Pasó dos veces: el 7 dic a la 01:36 y a las 06:56, la segunda con el servidor recién reiniciado (salida 137, `journalctl -k`). En la GPU, el mismo paso pidió 19 GB de una vez. AnomalyDINO queda **sin latencia con 5 vistas** en este hardware y fuera de e16. No cambia nada: ya es «inaceptable» por detección, y con 1 vista tarda 249 y 234 ms. Con 5 vistas procesa 5 veces más imágenes contra un banco de referencia 5 veces mayor, así que tampoco cabría en 100 ms (inferencia, **no medido**). No se probó una versión que procese las vistas de a una, porque cambiaría el método fuera del pre-registro.
