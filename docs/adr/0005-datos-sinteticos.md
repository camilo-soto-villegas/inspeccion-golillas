# ADR 0005 · Datos: 21 fotos reales y un generador de golillas sintéticas

**Estado:** aceptada · **Fecha:** 2026-11-27 · **Módulos:** `golillas/sintetico.py`, `experimentos/e00b_referencia_real.py`

## Contexto
Hay 21 fotos reales y ninguna tiene marcada a mano la silueta de la golilla. Con eso no se puede medir el error de un borde en décimas de píxel, ni probar defectos que no aparecen en las fotos.

## Decisión
1. **Generador sintético** con verdad exacta. Dibuja cada golilla 4 veces más grande y la reduce (bordes suaves como en una cámara). Agrega sombra, reflejo, rayas, desenfoque y compresión JPEG. Los rangos (radio 46–58 px, agujero 0,36–0,46 del radio, brillo, desenfoque) se ajustaron a las fotos reales. Genera 6 defectos: deformada, muesca exterior, corte radial, borde interior, mordida exterior y agujero descentrado.
2. **Referencia para las reales**: la silueta que eligen por mayoría 16 segmentaciones distintas. Solo es confiable en las buenas: en dos malas la mayoría se equivoca (incluye la sombra o pierde un brillo).

![Ejemplos de la referencia real](../figuras/e00b_referencia_real.jpg)

## Cómo se usan
- Entrenamiento: 600 sintéticas (300 buenas + 50 por defecto, semilla 5).
- Prueba: otras 600 (semilla 6), que no se miran hasta el proceso 6.
- Las 21 reales se usan con la prueba dejando una fuera (A) y con sus 7 versiones giradas (R).

## Lo que no se traslada a las fotos reales (sim2real)
- Un rasgo de textura separa malas reales con AUC 0,93, pero en sintéticas no sirve (0,51): el generador no imita bien esa textura. Por eso no se eligió.
- Los modelos de una clase calibrados solo con sintéticas marcan como malas el 100 % de las buenas reales (prueba B en el [ADR 0011](0011-p6-decision.md)). La decisión final se calibra con las 15 buenas reales.

## Defectos de superficie (2026-12-06, #33)
El banco original tenía solo defectos de forma, y con él se eligieron los rasgos (ADR 0010) y la decisión (ADR 0011): favorecía a los rasgos de forma por construcción. Ahora `golillas/sintetico.py` separa `DEFECTOS_FORMA` (los 6 de siempre) de `DEFECTOS_SUPERFICIE`, y `DEFECTOS` es la unión. Los de superficie parten de una golilla de forma sana y traen su verdad de terreno en `Sintetica.defecto_mascara`.

| Familia | Qué dibuja | Tamaño y contraste base | Cambia la máscara del material |
|---|---|---|---|
| `raya_fina` | línea clara u oscura, apenas curva | 14–40 px de largo, 1–2,5 px de ancho, 25–60 niveles | no |
| `mancha` | mancha de borde irregular, más clara u oscura | radio 4–9 px, 20–50 niveles | no |
| `perforacion` | poro pasante dentro del anillo | 30–150 px² | sí (hueco) |
| `rebaba_borde` | lengüeta que sale del borde exterior | 2–5 px de ancho, 3–8 px de largo | sí (suma material) |
| `brillo_especular` | reflejo claro alargado sobre el metal | semieje 6–14 × 2–5 px, +50–110 niveles | no |

- `generar(..., severidad=k)` multiplica el contraste (y el área del poro): sirve para ver a qué contraste se pierde un método.
- Los sorteos del defecto usan un generador aparte, así la golilla con y sin defecto es la misma imagen salvo el defecto (las pruebas lo comprueban). El sorteo por defecto de `generar` y `lote` sigue usando solo los de forma, de modo que los lotes de e00 a e08 salen idénticos; los de superficie se piden con `defecto=` o `defectos=DEFECTOS`.
- La golilla buena ya traía rayas finas (35 % de las piezas, 10–30 niveles, 5–18 px) y el borde brillante: la raya mala se separa de ellas por largo y contraste, no por existir.

**Lo que cubre:** defectos locales de superficie y de borde de tamaño pequeño y mediano, sobre una sola tonalidad de metal con ruido de grano.

**Lo que no cubre:** oxidación y manchas extensas o con color propio, picaduras en cantidad, textura de mecanizado o de recubrimiento distinta, golilla alabeada fuera del plano (solo la `deformada` imita el brillo), grietas de pelo (< 1 px), defectos en el canto o en la cara inferior, y cualquier cambio de color. Sigue sin ser una prueba de realismo: no reemplaza a los datos reales de MANTA (sim2real, sección anterior).

Volver al [árbol](../arbol.md).
