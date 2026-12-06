# Cómo capturar para que el defecto se vea

Esta guía es para quien vaya a **tomar sus propias fotos** de golillas. Este proyecto no tiene banco de fotos ni cámara propia ([ADR 0024](adr/0024-v8-demostrar-cumplimiento-y-alcance.md)), así que **todo lo que sigue es texto con fuentes, no un experimento**. Ninguna cifra de aquí se midió en el repo, salvo el recuadro «Lo que midió este repo».

La razón de fondo: si el defecto no se ve en la foto, ningún inspector, clásico o de IA, lo va a encontrar. En visión industrial, buena parte del resultado se decide **antes** del algoritmo, con la luz y la resolución.

## La tabla resumen

| Defecto | Cómo se ve mejor | Por qué | Fuentes |
|---|---|---|---|
| **Raya** | Luz rasante o de campo oscuro | La luz casi paralela a la cara se refleja en la raya y la deja brillante sobre fondo oscuro | [1], [2], [3] |
| **Mancha** | Luz difusa y pareja (campo claro) | Una mancha cambia el color o el brillo, no la forma: una luz despareja la tapa o la inventa | [2] (inferencia) |
| **Fragmento o borde roto** | Retroiluminación para el contorno; luz rasante o coaxial para el borde mismo | La silueta muestra el trozo que falta; la luz lateral muestra la arista | [1], [2] |
| **Perforación o poro** | Retroiluminación si atraviesa la pieza; luz rasante si es superficial | La luz de atrás pasa solo por el hueco; el poro superficial es una inferencia | [1], [3] |
| **Rebaba** | Retroiluminación (contorno); luz rasante en la cara | La rebaba cambia el contorno; sobre la cara es un relieve | [1], [2] (cara: inferencia) |
| **Deformación (cambio de forma global)** | Retroiluminación, mejor si es telecéntrica | Solo importa la silueta y la medida, sin reflejos | [1], [2] |
| **Protrusión o relieve** | Luz rasante, luz estructurada o fotometría estéreo | Se necesita la altura, y una foto plana la esconde | [3], [4], [5], [6] |
| **Metal brillante** | Luz difusa en domo, coaxial difusa o polarizada | Cada reflejo directo es una mancha blanca falsa | [1], [2], [3] |

Las **fuentes** están numeradas al final. Donde dice «inferencia», la fuente no habla de ese defecto en particular: es una conclusión nuestra a partir de lo que sí dice, y hay que probarla con una pieza real.

## Cómo elegir la luz

```mermaid
flowchart TD
    A[¿Qué quieres ver?] --> B{¿La silueta o la medida?}
    B -- sí --> C[Retroiluminación<br/>la pieza sale negra sobre fondo blanco]
    B -- no --> D{¿La pieza es brillante?}
    D -- sí --> E[Domo difuso, coaxial difusa o polarizada<br/>apaga los reflejos]
    D -- no --> F{¿El defecto tiene relieve?}
    F -- sí --> G[Luz rasante o campo oscuro<br/>el relieve lanza sombra o brilla]
    F -- no --> H[Luz difusa y pareja<br/>se ve el color y el brillo]
    G --> I{¿Necesitas la altura?}
    I -- sí --> J[Luz estructurada o fotometría estéreo]
    E --> K[Si además buscas rayas: prueba también luz rasante<br/>sobre una pieza real y quédate con la que se vea mejor]
```

## Cada técnica en una frase

| Técnica | Qué es | Sirve para | Cuesta |
|---|---|---|---|
| **Retroiluminación** | La luz está detrás de la pieza; la cámara ve su sombra | Contorno, agujeros, medidas | Elimina el detalle de la superficie [1], [3] |
| **Campo oscuro o luz rasante** | La luz llega casi paralela a la cara, así que casi nada rebota hacia la cámara, salvo lo que sobresale o está rayado | Rayas, relieves, bordes | Puede dar puntos de luz y sombras duras [2], [3] |
| **Campo claro difuso** | Luz parejita desde el lado de la cámara | Color, manchas, impresiones | Con piezas brillantes, da reflejos [2], [3] |
| **Domo** | Una cúpula que ilumina desde casi todos los ángulos («día nublado») | Piezas brillantes, curvas o con relieve | Grande y debe ir cerca de la pieza [1], [2] |
| **Coaxial** | La luz entra por el mismo eje que la cámara, con un espejo semitransparente | Superficies planas y brillantes | Grande, con poca distancia de trabajo [1], [3] |
| **Luz estructurada** | Se proyecta un patrón (rayas, puntos) y su deformación da la altura | Relieve, faltantes, topografía | Algunos colores absorben el patrón [3] |
| **Fotometría estéreo** | La cámara no se mueve y se toman varias fotos cambiando de dónde viene la luz; con ellas se calcula la inclinación de cada punto de la superficie | Relieves, abolladuras, rayas finas | Falla con sombras proyectadas y reflejos entre partes [5], [6] |

Una advertencia entre fuentes: Edmund Optics recomienda el campo oscuro para objetos **transparentes** y dice que para opacos no es útil [3]. Keyence y Opto Engineering lo usan sobre superficies opacas, con luz rasante frontal, para rayas y relieves [1], [2]. No se contradicen: es otra geometría. En una golilla opaca se usa la luz rasante frontal.

## Cuántos píxeles debe cubrir el defecto más chico

**La cuenta.** La cámara necesita `Rc = FOV × Nf / Sf`, donde `FOV` es el ancho del campo que ves, `Sf` el tamaño del defecto más chico que no quieres perder y `Nf` los píxeles que deben cubrirlo. Esta fórmula la recomienda el *Handbook of Machine and Computer Vision* (Hornberg, ed.), según la cita [7]; el libro no se abrió. [7] dice, además, que **no hay un `Nf` universal**.

Ejemplo (inventado, para ilustrar): campo de 60 mm, defecto de 0,2 mm y 3 px por lado dan 60 × 3 / 0,2 = 900 px en ese lado.

| Qué quieres | Píxeles por lado | Fuente |
|---|---|---|
| **Piso para que el defecto exista en la imagen** | al menos 2 (y no trabajar justo en el límite de Nyquist, porque medio píxel de desplazamiento lo puede borrar) | [3b] |
| **Medir con tolerancia estable** | unos 5 px como unidad mínima de tolerancia (10 veces la repetibilidad de 0,5 px) | [8] |
| **Detectar con holgura: «3 × 3 a 5 × 5 px»** | **sin fuente** | ver abajo |

**Qué no se pudo comprobar.** La regla de que el defecto cubra unos 3 × 3 px para detectar y unos 5 × 5 para clasificar o medir aparece en resultados de búsqueda atribuida a artículos de Automate y de Photonics, pero esas páginas dieron «403 Forbidden» y **no se leyeron**. Por eso aquí **no se afirma**. Lo que sí está respaldado es el piso de 2 px [3b] y los 5 px de la medición [8]. Si necesitas decidir ya, usa 3 px como mínimo de trabajo y confirma con piezas reales con el defecto más chico que te importe.

Dos cosas más que sí dicen las fuentes: un contraste de al menos 20 % en el sistema como mínimo [3b], y que el contraste del propio defecto pesa tanto como su tamaño (ver el recuadro siguiente).

## Lo que midió este repo

En las golillas de **MANTA** casi todo defecto cubre al menos una celda de la red del modelo: solo del 1 % (Dinomaly) al 7 % (AnomalyDINO) de las 579 vistas con defecto quedan bajo una celda. Lo que más pesa es el **contraste**. En la golilla amarillo-verde, Dinomaly marca entre 0 % y 15 % de las vistas con raya (contraste mediano 17, el de `e15_geometria.csv`) y la mancha pasa de 18 % en el tercil chico a 100 % en el grande. Las rayas y manchas de bajo contraste son las que se escapan: **más resolución sola no las arregla; ayuda la luz que les dé contraste**.

En la **tableta roja** el problema es otro: la protrusión está anotada como **la tableta entera**. La máscara de MANTA coincide con la silueta de la pieza (IoU mediano 0,97), así que no localiza el defecto y no sirve para medir su tamaño. Detalle y cifras en el [ADR 0026, sección Resultado, parte A](adr/0026-observabilidad-protrusion.md). Es un relieve global, justo el tipo de defecto que pide luz rasante o altura (tabla de arriba).

Esto describe lo que pasó con MANTA (plástico moldeado, fotos ya tomadas). No dice cuánto mejoraría cada técnica de luz: eso no se midió.

## Lista corta antes de comprar o armar nada

1. Anota el defecto más chico que **no** puedes dejar pasar (en milímetros).
2. Decide qué ves de él: silueta, relieve, color o brillo (tabla resumen).
3. Calcula los píxeles con la fórmula y usa al menos 2 por lado, con holgura.
4. Prueba **dos luces** con tres piezas reales con ese defecto y tres buenas, y guarda las fotos.
5. Fija luz, distancia y exposición, y no los cambies entre las piezas buenas y las malas.

Los puntos 4 y 5 son un criterio del repo, **sin fuente**. Las fuentes solo dicen que la geometría de luz se elige según la pieza y el defecto.

## Fuentes

Cada una se abrió y se leyó, salvo [7]. Los DOI se comprobaron en Crossref.

| N.º | Fuente | Qué se usó |
|---|---|---|
| [1] | Keyence, «Machine Vision Lighting Selection Guide»: <https://www.keyence.com/products/vision/vision-sys/resources/vision-sys-resources/basics-of-lighting-selection.jsp> | Retroiluminación (contorno, agujeros y huecos, mala para detalle de superficie), domo (brillante, con bultos), coaxial (plana y brillante), luz rasante (rayas, relieve) |
| [2] | Opto Engineering, «Illumination geometries and techniques»: <https://www.opto-e.com/en/basics/illumination-geometries-and-techniques> | Campo claro y campo oscuro frontal (rayas), retroiluminación y telecéntrica (bordes, medidas), coaxial (brillante), domo y domo con luz rasante |
| [3] | Edmund Optics, «Choose the Correct Illumination» (espejo europeo; la versión .com devolvió 403): <https://www.edmundoptics.eu/knowledge-center/application-notes/illumination/choose-the-correct-illumination/> | Tabla de luz rasante, difusa, axial difusa, estructurada, polarizada, campo oscuro y retroiluminación con sus costos |
| [3b] | Edmund Optics, «Sensors and Lenses» (espejo europeo): <https://www.edmundoptics.eu/knowledge-center/application-notes/imaging/sensors-and-lenses/> | Piso de 2 px por rasgo, no trabajar en Nyquist, contraste mínimo de 20 % |
| [4] | Ogun, Chamberlain, Phairatt, Tailor y Jackson (2014), «An active three-dimensional vision system for automated detection and measurement of surface defects», *Proc. IMechE Part B* 228(12): 1543-1549. DOI [10.1177/0954405414522604](https://doi.org/10.1177/0954405414522604) (solo el resumen) | Fotometría estéreo para marcar zonas sospechosas en acero plano con defectos conocidos |
| [5] | Woodham, R. J. (1994), «Gradient and curvature from photometric stereo including local confidence estimation», *J. Opt. Soc. Am. A* 11: 3050-3068. DOI [10.1364/JOSAA.11.003050](https://doi.org/10.1364/JOSAA.11.003050); preprint: <https://www.cs.ubc.ca/~woodham/papers/Woodham94a-preprint.pdf> | Qué es la fotometría estéreo: varias fotos desde un mismo punto con luz distinta, orientación y curvatura locales |
| [6] | Mismo trabajo [5] | La fotometría estéreo falla con sombras proyectadas e interreflejos |
| [7] | Clark y Clark (2019), «Deriving a Quantitative Relationship Between Resolution and Human Classification Error», arXiv: <https://arxiv.org/abs/1908.09183>; cita a Hornberg (ed.), *Handbook of Machine and Computer Vision*, 2.ª ed. (**el libro no se abrió**; capítulo no verificado) | La fórmula `Rc = FOV × Nf / Sf` y que `Nf` no está fijado |
| [8] | Keyence, «2D Measurement Inspection»: <https://keyence.com/ss/products/vision/visionbasics/basic/practice02> | Unidad mínima de tolerancia de unos 5 px (10 veces una repetibilidad de 0,5 px) |

**Fuentes buscadas que no se obtuvieron:** Cognex, MVTec y Stemmer Imaging no devolvieron una página utilizable. Automate (artículo sobre inspección de defectos) y Photonics (Holst) dieron 403, por eso no se cita la regla de 3 × 3 ni la de 4 px de espaciado.

## Glosario corto

| Término | Qué significa aquí |
|---|---|
| **Retroiluminación** | Luz detrás de la pieza; la cámara ve la sombra. |
| **Campo claro** | La luz rebota directo hacia la cámara; lo plano se ve claro y el defecto, oscuro. |
| **Campo oscuro** | La luz va de lado y no entra a la cámara; solo se ve brillar lo que sobresale o está rayado. |
| **Luz rasante** | La luz que llega casi paralela a la cara de la pieza. |
| **Domo** | Cúpula de luz difusa que ilumina desde casi todos los ángulos. |
| **Coaxial** | Luz que viaja por el mismo eje que la cámara. |
| **Telecéntrica** | Óptica o luz con rayos paralelos; no cambia el tamaño aparente si la pieza se acerca o se aleja un poco. |
| **Luz estructurada** | Un patrón proyectado sobre la pieza cuya deformación entrega la altura. |
| **Fotometría estéreo** | Varias fotos con la luz en distintas posiciones para calcular la inclinación de la superficie. |
| **Nyquist** | El límite de muestreo: un rasgo debe cubrir al menos 2 píxeles para existir en la imagen. |
| **FOV** | Campo de visión: el trozo de mundo que ve la cámara. |
| **Celda** | Cuadro de la red del modelo; un defecto bajo una celda puede no aparecer en su entrada. |
| **Contraste** | Diferencia de brillo entre el defecto y lo que lo rodea. |

Volver al [índice](README.md).
