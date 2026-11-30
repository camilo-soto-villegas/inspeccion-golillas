# ADR 0021 · v6: de dónde salen los datos que deciden, sin fotos propias

**Estado:** propuesta, 28 nov 2026 · **Fecha:** 2026-11-28 · **Nivel:** N1 (datos de la v6) · No toca la corrida de e13 ni el criterio del [ADR 0017](0017-n0-v2-estado-del-arte.md)

## Contexto
El [ADR 0019](0019-v6-metodo-de-seleccion.md) pide, para que la v6 decida con confianza estadística, una prueba sellada nueva con **149 malas o más por tipo de golilla**: con 149 malas y ninguna perdida, la no detección queda bajo 2 % con 95 % de confianza. La prueba de MANTA ya se usó en e13. El 28 nov Camilo decidió que ese set sale de datasets de internet, y que las fotos propias quedan descartadas (D2).

## Búsqueda (28 nov 2026)
Se buscó en Zenodo, figshare y Hugging Face (con sus API), en Kaggle (con su conector), en Roboflow Universe (la búsqueda «washer defect», 300 proyectos, en el navegador) y en la web. Se leyeron solo fichas, conteos y licencias. No se bajó ni se abrió ninguna imagen.

| Fuente | Qué apareció | Por qué no sirve |
|---|---|---|
| Zenodo | CSEM-MISD | Ya visto: 50 golillas, todas malas ([ADR 0013](0013-datos-publicos.md)) |
| figshare | Solo MANTA | Ver abajo |
| Hugging Face | Nada de golillas: lavadoras, robots que manipulan golillas y fijaciones en 3D | No son fotos de inspección |
| Kaggle | Solo «Simplified washers» | Ya visto: son dibujos |
| Roboflow | Los más grandes con defectos: NKUST «new washer» (436 fotos) y «ASVDF washer new» (460), sin clase buena; «Washer Defect Detection» de Project 1 (320 fotos, clases Scratches, Rust, Round y Spot, CC BY 4.0), sin una clase buena declarada; «washer_project» de cvdemo (235 fotos de 4 tipos de golilla más «anomaly», CC BY 4.0) | Ninguno trae una clase buena y 149 malas de un mismo tipo. Los que tienen buenas (saksit, renuka-p y Washer Classifier) ya se vieron y no pasan ni la regla de 20 malas de prueba del ADR 0017 |
| Web | Edge Impulse, MassMEP, Kaputt (logística, no golillas), ISP-AD (serigrafía) | Ya vistos o de otra pieza |

**La MANTA completa no trae más malas.** Su red_washer (figshare [27937518](https://figshare.com/articles/dataset/manta-mechanics-button_gear_nut_nut_cap_red_washer/27937518), 3.186.319.420 bytes) y su yellow_green_washer ([27937521](https://figshare.com/articles/dataset/manta-mechanics-terminal_screw_wrie_cap_square_button_cap_yellow_green_washer/27937521), 1.400.208.198 bytes) se describen en la tabla I del [suplementario](https://openaccess.thecvf.com/content/CVPR2025/supplemental/Fan_MANTA_A_Large-Scale_CVPR_2025_supplemental.pdf): la roja tiene 2.076 buenas de entrenamiento, 148 buenas de prueba y 74 malas; la amarillo-verde, 2.072, 144 y 72. El paper dice que todas las piezas anómalas van a la prueba, con el doble de buenas. Son los mismos conteos de prueba de la Tiny. Conclusión: **la completa tiene las mismas 74 y 72 malas** que e13 ya usó, más unas 1.500 buenas por tipo que nunca se han visto. Que la Tiny sea un subconjunto de la completa se comprobó al bajarla (ver abajo).

**Bajada y sellada (28 nov 2026, con el OK de Camilo en el chat).** Los dos archivos llegaron a norea con el tamaño y el MD5 de figshare; sus SHA-256 y las huellas de los árboles (2.372 y 2.360 archivos, que calzan con la tabla I) quedan en `scripts/descargar_datos.py`. Comprobado solo con nombres y bytes, sin decodificar ninguna imagen (`scripts/sellar_manta_completa.py`): las 800 piezas de cada golilla de la Tiny están en la completa con el mismo nombre y en la misma partición, y **la prueba de la completa es exactamente la de la Tiny**. Los archivos no son idénticos porque la completa tiene más resolución (unas 4 veces más bytes por pieza). **Buenas nuevas, nunca vistas: 1.498 en la roja y 1.488 en la amarillo-verde**, selladas con su SHA-256 en `data/sellos/manta_completa_<tipo>/buenas_nuevas.csv`. Cómo se usan para medir el falso rechazo quedó fijado antes de decodificarlas (sección D3, abajo).

**Revisión de NKUST y ASVDF (28 nov 2026, a pedido de Camilo, solo fichas y nombres de archivo).** Se revisaron porque eran los únicos con más fotos que los ya vistos, por si sus fotos sin cajas fueran golillas buenas. En la lista de imágenes de Roboflow Universe se leyeron los 436 nombres de archivo de NKUST «new washer» ([nkust-xzkza/new-washer](https://universe.roboflow.com/nkust-xzkza/new-washer), CC BY 4.0) y los 460 de «ASVDF washer new» ([nnnk/asvdf-washer-new](https://universe.roboflow.com/nnnk/asvdf-washer-new)). No se bajó ningún archivo; solo una captura de pantalla reducida mostró por accidente unas 6 miniaturas de NKUST.
- **No hay buenas.** Las 4 clases de los dos sets son defectos (`break`, `fla`, `saw` y `scr`), y ninguno de los 896 nombres sugiere una golilla buena: todos nombran un defecto (break, heavy, light o saw) y un color (rojo o rosado). Que no haya fotos sin cajas queda **no verificado**: la ficha pública no lo muestra, y para comprobarlo habría que bajar las etiquetas.
- **ASVDF es el mismo set,** procesado: cada nombre es uno de NKUST con el sufijo `_ASVDF`.
- **Son menos piezas de lo que parece.** Los nombres repiten la pieza volteada (`_horizontal_`, `_vertical_` y `_horizontal_vertical_`). Sin contar los volteos quedan unas 140 piezas, recortadas de 23 fotos de origen, con unas 89 rojas y 48 rosadas. Unas 88 piezas aparecen en más de una partición (train, valid y test), es decir, hay fuga dentro del set.
- **Conclusión: no sirven como prueba sellada,** ni con la vara baja: sin buenas del mismo montaje no se calibra el umbral, y ni las rojas llegan a las 99 malas que pediría la meta de 3 % con 95 % de confianza.

**Segunda búsqueda (28 nov 2026, a pedido de Camilo, solo fichas, listados y nombres de archivo, sin bajar datos).** Se buscó en Mendeley Data, IEEE DataPort, GitHub, Papers with Code y portales chinos (búsqueda «垫圈 缺陷 数据集»), y piezas anulares parecidas (O-rings, sellos y anillos de retención).

| Fuente | Qué es | Por qué sirve o no |
|---|---|---|
| Real-IAD (CVPR 2024, [Hugging Face](https://huggingface.co/datasets/Real-IAD/Real-IAD), CC BY-NC-SA 4.0 según su ficha) | 30 objetos, 5 vistas | Ninguna de sus 30 categorías es un anillo ni una golilla (figura 2 del paper) |
| Real-IAD D³ (CVPR 2025) | 20 objetos, 2D y 3D | Ninguna golilla ni anillo (listado de archivos en Hugging Face) |
| **Real-IAD Variety** ([Hugging Face](https://huggingface.co/datasets/Real-IAD/Real-IAD_Variety), Pattern Recognition 2026) | 160 objetos, 5 vistas (una cenital y cuatro laterales), 198.960 imágenes | **Única candidata** (descartada el 29 nov en el [ADR 0022](0022-v7-certificar-con-pocas-malas.md): no es golilla; nota del 30 nov, #15): `retaining_ring`, un anillo de retención metálico (4,02 GB, uno de los archivos más grandes del set). No trae golillas. Ver abajo |
| Roboflow «oringdefect» (CC BY 4.0) | O-rings con clase `good` | 227 fotos en total |
| GitHub `xika1234/automotive-seal-ring-dataset` | Sellos de ECU de auto | Solo malas, sin licencia, datos en Baidu |
| GitHub `lonlonago/Screw-Bolt-and-Washer…` | 143 cajas de golilla mala y 367 buenas | De pago ($89), sin licencia ni fuente original, con rotaciones aumentadas |
| Mendeley, IEEE DataPort, 3D (Open-Industry, IEC3D-AD) | Telas, obleas, rodamientos; golillas en nubes de puntos 3D | No son fotos de golillas, o son 3D |

**Real-IAD Variety, `retaining_ring`: lo que se sabe y lo que no.** Es metálico y viene en 5 vistas, como MANTA, así que el protocolo de e13 se aplica igual, y el proyecto nunca lo ha mirado (el [catastro](../estado-del-arte.md) solo lo nombró). Pero:
- **No es una golilla:** es un anillo de retención (tipo Seeger), plano y anular, que cumple otra función. Usarlo como tipo de golilla es una decisión de alcance de Camilo.
- **No se sabe cuántas malas y buenas trae.** El promedio del set es de unas 199 piezas malas y unas 50 buenas por categoría (31.809 y 7.981 piezas en 160 categorías, sección 4.1 del paper). Si `retaining_ring` está en el promedio, pasa las 149 malas, pero con unas 50 buenas solo alcanza para ajustar con unas 17 y calibrar con 33 (α = 3 %), y no quedan buenas para medir el falso rechazo. Todo esto es **no verificado** por categoría: los conteos están en `realiadvariety_jsons.zip` (2,27 MB), que pide aceptar las condiciones del set en Hugging Face.
- **Licencia: no verificada.** El `LICENSE.txt` del set pide la misma aceptación. Pesa lo mismo que el de Real-IAD (20.850 bytes), que es CC BY-NC-SA 4.0 y «solo para investigación», pero eso no se comprobó.

**Resultado: no se identificó un conjunto de datos público que cumpliera todos los criterios de elegibilidad definidos durante la búsqueda** (149 malas o más de un mismo tipo de golilla, con buenas del mismo montaje). *Redacción corregida el 30 nov 2026 (#15): antes decía «no hay un set público con 149 malas por tipo».* Ni sumando las dos golillas de MANTA (146), que además son tipos distintos y el criterio es por tipo.

## Opciones sin fotos propias
| # | Opción | Qué puede decidir | Costo | Problema |
|---|---|---|---|---|
| A | **Falsas alarmas con las buenas nuevas de la MANTA completa** (1.498 y 1.488, nunca vistas; bajadas y selladas el 28 nov) | El falso rechazo, con confianza: con 1.000 buenas y una tasa real del 3 %, la cota superior del 95 % queda en 4,1 %, bajo el 5 % del AIAG | 4,59 GB, ya bajados con el OK de Camilo; las de la Tiny se quitaron por nombre; falta el hash perceptual del P2 | La detección no gana nada: las malas siguen siendo las de e13 |
| B | **Defectos sintéticos sobre buenas reales** (rayas, manchas, abolladuras y grietas, los tipos que todos pierden en e13), al estilo de DRAEM o CutPaste | Nada: solo informa | Sin datos nuevos; código propio | Un defecto pintado no es uno de fábrica, y se diseñaría sabiendo qué falló en e13 |
| C | **Probar «marginal» con las 72–74 malas de MANTA** (no detección ≤ 5 %): con ninguna perdida, la cota del 95 % queda en 3,97 % (74) y 4,08 % (72) | Nada: solo informa | Ninguno | Esas malas ya se miraron en e13 y orientaron la v6: no son una prueba sellada. Además, el proyecto adopta solo lo aceptable |
| D | **La v6 solo informa**, con el embudo corrido en los sets de desarrollo | Nada | Ninguno | El ADR 0004 sigue en revisión |
| E | **Pedir datos a los autores de MANTA** (más malas, o una prueba nueva) | La detección, si los mandan | Un correo, que sale solo con el OK de Camilo | No depende del proyecto; puede no haber respuesta |

**Recomendación: D + A, y B como informe.** La v6 no puede decidir la detección con confianza sin malas nuevas, así que se declara que solo informa. Lo que sí puede decidir con datos públicos es el falso rechazo, con las buenas nuevas de la MANTA completa: es la mitad de la prueba de aceptación de la VDI 2632-3, la que se puede hacer bien. Los defectos sintéticos muestran hasta dónde llega cada método, sin decidir. E queda como opción si Camilo quiere escribir a los autores.

## Cómo se mide el falso rechazo con las buenas nuevas (D3, fijado el 28 nov 2026, antes de decodificarlas)
Hasta este commit, ningún programa ha decodificado una buena nueva. Este protocolo se fija antes de hacerlo, como el del ADR 0017.

1. **Qué se mide.** Solo el falso rechazo: cuántas buenas nuevas retira cada finalista de la v6. Los finalistas, de 1 a 3, salen del embudo del [ADR 0019](0019-v6-metodo-de-seleccion.md) (etapas 1 a 4) con datos de desarrollo y se fijan en un commit antes de la medición, con su configuración y su umbral. No se mide con los 8 métodos de e13: medir con muchos y quedarse con el que sale mejor sería elegir con la prueba. Hasta que haya finalistas, las buenas nuevas no se usan.
2. **Umbral.** El conformal con α = 3 %, calibrado con las buenas que calibran de la partición sellada de la Tiny, igual que en e13. No se recalibra con las buenas nuevas.
3. **Pieza y puntaje.** Igual que en e13: las 5 vistas y el puntaje máximo en la IA, la vista de arriba en la clásica (sin medir = se retira). La latencia no se mide aquí.
4. **Resolución.** Los modelos se ajustan con la Tiny, así que cada vista de la completa se reduce al tamaño de la Tiny (256 × 256 px). El método de reducción se elige antes, sin tocar las buenas nuevas: con las piezas que ajustan de la Tiny, que también están en la completa, se prueba INTER_AREA, bilineal con antialias y Lanczos, y gana el que deja la menor diferencia media por píxel con la Tiny. **Control que puede fallar:** con ese método, las buenas de prueba de la Tiny (148 y 144, ya usadas en e13 y por eso libres) se puntúan dos veces, en su versión Tiny y en la reducida de la completa. Si la prueba exacta de McNemar sobre «retirada o no» da p < 0,05 en algún finalista y tipo, la reducción cambia los puntajes: la medición de ese tipo solo informa y no demuestra nada.
5. **Fuga.** Antes de puntuar, `scripts/fuga.py` compara cada buena nueva (reducida) con las que ajustan y calibran de la Tiny. Las que queden bajo el umbral de fuga (percentil 1 de la referencia) se sacan y se informa cuántas son. Sacarlas solo puede subir el falso rechazo, porque una foto casi repetida del entrenamiento se juzga buena con más facilidad.
6. **Criterio, por tipo.** El finalista demuestra un falso rechazo ≤ 5 % (clase «aceptable» del AIAG) si la cota superior del intervalo exacto de Clopper-Pearson al 95 % (`ic_exacto`) queda en 5 % o menos. Con todas las buenas nuevas, eso es **58 falsas o menos de 1.498 en la roja y 57 o menos de 1.488 en la amarillo-verde**; si la fuga saca piezas, el límite se recalcula con el mismo método. Con 2 o 3 finalistas, se corrige con Holm sobre la prueba binomial exacta de una cola (H₀: tasa ≥ 5 %, α = 0,025), como pide el ADR 0019.
7. **Una sola vez,** en norea, con el candado de GPU tomado. El resultado se publica pase o no pase.

**Qué no dice este resultado.** La detección no gana nada: las malas siguen siendo las 74 y 72 de e13. Un finalista que pase esto tiene demostrado el falso rechazo, no la aceptación completa del AIAG, y la v6 sigue sin poder decidir la detección (opción D).

## Lo que no se hace
- Usar las malas de MANTA, ya vistas, como prueba sellada de la v6.
- Mirar o decodificar las buenas nuevas antes de fijar en un commit cómo se usan.
- Escribir a los autores sin el OK de Camilo.
- Subir imágenes de los datasets al repo.

Volver al [árbol](../arbol.md).
