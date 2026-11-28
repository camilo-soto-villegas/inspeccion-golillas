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

**Bajada y sellada (28 nov 2026, con el OK de Camilo en el chat).** Los dos archivos llegaron a norea con el tamaño y el MD5 de figshare; sus SHA-256 y las huellas de los árboles (2.372 y 2.360 archivos, que calzan con la tabla I) quedan en `scripts/descargar_datos.py`. Comprobado solo con nombres y bytes, sin decodificar ninguna imagen (`scripts/sellar_manta_completa.py`): las 800 piezas de cada golilla de la Tiny están en la completa con el mismo nombre y en la misma partición, y **la prueba de la completa es exactamente la de la Tiny**. Los archivos no son idénticos porque la completa tiene más resolución (unas 4 veces más bytes por pieza). **Buenas nuevas, nunca vistas: 1.498 en la roja y 1.488 en la amarillo-verde**, selladas con su SHA-256 en `data/sellos/manta_completa_<tipo>/buenas_nuevas.csv`. Antes de usarlas para medir el falso rechazo hay que fijar en un commit cómo (resolución, qué métodos y el criterio), y revisar con `scripts/fuga.py` que no sean fotos repetidas de las que ya se usaron.

**Resultado: no hay un set público con 149 malas por tipo.** Ni sumando las dos golillas de MANTA (146), que además son tipos distintos y el criterio es por tipo.

## Opciones sin fotos propias
| # | Opción | Qué puede decidir | Costo | Problema |
|---|---|---|---|---|
| A | **Falsas alarmas con las buenas nuevas de la MANTA completa** (1.498 y 1.488, nunca vistas; bajadas y selladas el 28 nov) | El falso rechazo, con confianza: con 1.000 buenas y una tasa real del 3 %, la cota superior del 95 % queda en 4,1 %, bajo el 5 % del AIAG | 4,59 GB, ya bajados con el OK de Camilo; las de la Tiny se quitaron por nombre; falta el hash perceptual del P2 | La detección no gana nada: las malas siguen siendo las de e13 |
| B | **Defectos sintéticos sobre buenas reales** (rayas, manchas, abolladuras y grietas, los tipos que todos pierden en e13), al estilo de DRAEM o CutPaste | Nada: solo informa | Sin datos nuevos; código propio | Un defecto pintado no es uno de fábrica, y se diseñaría sabiendo qué falló en e13 |
| C | **Probar «marginal» con las 72–74 malas de MANTA** (no detección ≤ 5 %): con ninguna perdida, la cota del 95 % queda en 3,97 % (74) y 4,08 % (72) | Nada: solo informa | Ninguno | Esas malas ya se miraron en e13 y orientaron la v6: no son una prueba sellada. Además, el proyecto adopta solo lo aceptable |
| D | **La v6 solo informa**, con el embudo corrido en los sets de desarrollo | Nada | Ninguno | El ADR 0004 sigue en revisión |
| E | **Pedir datos a los autores de MANTA** (más malas, o una prueba nueva) | La detección, si los mandan | Un correo, que sale solo con el OK de Camilo | No depende del proyecto; puede no haber respuesta |

**Recomendación: D + A, y B como informe.** La v6 no puede decidir la detección con confianza sin malas nuevas, así que se declara que solo informa. Lo que sí puede decidir con datos públicos es el falso rechazo, con las buenas nuevas de la MANTA completa: es la mitad de la prueba de aceptación de la VDI 2632-3, la que se puede hacer bien. Los defectos sintéticos muestran hasta dónde llega cada método, sin decidir. E queda como opción si Camilo quiere escribir a los autores.

## Lo que no se hace
- Usar las malas de MANTA, ya vistas, como prueba sellada de la v6.
- Mirar o decodificar las buenas nuevas antes de fijar en un commit cómo se usan.
- Escribir a los autores sin el OK de Camilo.
- Subir imágenes de los datasets al repo.

Volver al [árbol](../arbol.md).
