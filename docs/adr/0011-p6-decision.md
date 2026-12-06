# ADR 0011 · P6 Decisión: Mahalanobis con umbral de Hotelling

**Estado:** aceptada (umbral revisado el 2026-12-06, #28) · **Fecha:** 2026-11-27 · **Nivel:** N3 · **Script:** `experimentos/e06_decision.py`

## Contexto
Con los 4 rasgos hay que decidir "aprobar" o "retirar". Hay 15 buenas y solo 6 malas reales, y en planta lo normal es tener muchas piezas buenas de referencia y pocas malas.

## Opciones (10)
- **De una clase** (solo ven buenas): tolerancias por rasgo (mediana ± k·MAD), Mahalanobis con umbral χ², Mahalanobis con umbral de Hotelling, Isolation Forest, One-Class SVM.
- **Supervisados** (ven buenas y malas): regresión logística, árbol, SVM, random forest, k-NN.

## Pruebas
- **A**: 21 reales, dejando una fuera.
- **R**: las 7 versiones giradas de la foto que quedó fuera (147 casos).
- **B**: calibrar solo con sintéticas y probar en las 21 reales.
- **C**: 600 sintéticas de entrenamiento → 600 de prueba.

## Criterio
Entre los que detectan 6/6 malas en A y ≥ 99 % en R, el de menos falsas alarmas (A y R). Empate → mejor en C. Si sigue el empate, uno de una clase.

## Resultado
| Modelo | Tipo | A: malas | A: falsas | R: malas | R: falsas | C: malas | C: falsas |
|---|---|---|---|---|---|---|---|
| **Mahalanobis + Hotelling ★** | una clase | **6/6** | **0/15** | **100 %** | **0 %** | 100 % | 3,0 % |
| Mahalanobis + χ² | una clase | 6/6 | 0/15 | 100 % | 1,9 % | 100 % | 3,0 % |
| tolerancias (k = 8) | una clase | 5/6 | 0/15 | 95 % | 0 % | 98 % | 1,3 % |
| Isolation Forest | una clase | 6/6 | 6/15 | 100 % | 36 % | 100 % | 11,7 % |
| One-Class SVM | una clase | 6/6 | 10/15 | 100 % | 67 % | 100 % | 8,0 % |
| random forest | supervisado | 4/6 | 0/15 | 79 % | 0 % | 99 % | 0,3 % |
| SVM | supervisado | 4/6 | 0/15 | 79 % | 0 % | 39 % | 1,0 % |
| logística | supervisado | 4/6 | 0/15 | 67 % | 0 % | 48 % | 1,0 % |
| k-NN | supervisado | 4/6 | 0/15 | 69 % | 0 % | 80 % | 11,0 % |
| árbol | supervisado | 2/6 | 1/15 | 48 % | 6,7 % | 95 % | 3,0 % |

Intervalos de confianza al 95 % del elegido en A: malas 6/6 → 54–100 %; falsas 0/15 → 0–22 %.

![Modelos comparados](../figuras/e06_decision.png)

## Decisión
**Mahalanobis con umbral de Hotelling**, calibrado con las 15 buenas reales (`golillas/calibracion.json`). Los supervisados fallan en A porque aprenden con 5 malas por vuelta. El umbral χ² supone que la forma de las buenas se conoce perfecto; con 14–15 piezas no es así, y retiró 2 de 105 buenas giradas. Hotelling corrige por el tamaño de muestra (umbral ≈ 63 con 14 buenas y 56 con las 15, en vez de 18,5) y queda en 0/105.

## Revisiones
- **Prueba R agregada:** al simular la línea con fotos giradas aparecieron buenas retiradas que la prueba A no mostraba. Desde entonces cada modelo se mide también girando las fotos.
- **Prueba B:** calibrados solo con sintéticas, todos los modelos de una clase y el random forest retiran el 100 % de las buenas reales; los otros supervisados retiran pocas (0–13 %), pero se les escapan entre 1 y 4 de las 6 malas. Por eso la calibración final usa buenas reales, como se haría en planta con piezas patrón.
- El k de las tolerancias se eligió antes, solo con sintéticas de entrenamiento.

![Barrido de k en las tolerancias](../figuras/e06_barrido_k.png)

## Revisión 2026-12-06 · el umbral de Hotelling no calzaba (#28)
**Problema.** La fórmula de Hotelling, d(n+1)(n−1)/(n(n−d))·F(p; d, n−d), vale para la covarianza muestral insesgada. El código mide la distancia con StandardScaler y Ledoit-Wolf (covarianza encogida), así que el umbral deja de corresponder a p = 0,999. Simulación gaussiana con n = 15 y d = 4: la falsa alarma real queda entre 0,001 % y 0,01 % según la correlación (unas 10 a 100 veces menos que el 0,1 % declarado). Se retiran menos buenas, pero también se pierde sensibilidad ante malas cercanas al límite. Los resultados de la tabla de arriba (0/15 y 0/105 falsas) son reales; lo que no era cierto es la cobertura que se les atribuía.

**Opciones.** (1) Mantener Ledoit-Wolf y calibrar el umbral con las propias buenas, de forma conformal como en e13. (2) Covarianza muestral insesgada con Hotelling, que con n = 15 y d = 4 deja 11 grados de libertad y una covarianza muy ruidosa, sin la estabilidad que dio Ledoit-Wolf en las pruebas A y R.

**Decisión: opción 1.** No hay razón fuerte para la 2: la elección de Ledoit-Wolf se hizo con las pruebas A, R, B y C de este ADR, y cambiar el estimador obligaría a repetirlas. El umbral nuevo se calcula dejando una buena fuera: cada una de las 15 se puntúa con un modelo (StandardScaler + Ledoit-Wolf) ajustado con las otras 14, y el umbral es el puntaje conformal de esos 15 valores, multiplicado por g(15)/g(14) = 0,975, con g(n) = (n+1)(n−1)/(n(n−d)), que lleva los puntajes de modelos de 14 a la escala del modelo de 15. Puntuar las buenas con el modelo que las incluye no sirve: queda muy bajo (falsa alarma de 15 a 16 % en la simulación).

**Qué α se alcanza con 15 buenas.** El umbral conformal es el puntaje de rango ⌈(n+1)(1−α)⌉ de n buenas, y ese rango no puede pasar de n. Con n = 15 el menor α es 1/16 = 6,25 %: **p = 0,999 no se puede alcanzar** (haría falta n ≥ 999 buenas; con α < 1/16 el umbral sale infinito). El inspector queda calibrado a α = 6,25 % (p = 0,9375).

**Comprobación (criterio de #28).** Buenas nuevas gaussianas, n = 15 y d = 4, dos matrices de correlación (identidad y otra con correlaciones de ±0,2 a 0,5), 2.000 calibraciones de 300 piezas nuevas cada una (`tests/test_decision.py`, marcada `lento`): falsa alarma de 4,6 % a 4,8 % frente al nominal de 6,25 %, es decir entre −23 % y −26 %, dentro de ±30 %. Es conservador y no exacto: dejar una fuera pone a los puntajes en un modelo de 14 piezas. Sin la razón de escala la desviación era de −24 % a −32 %, al borde del límite. Hotelling con Ledoit-Wolf dio 0,001 % a 0,01 %.

**Efecto.** `golillas/calibracion.json` pasa de umbral 56,2 (Hotelling, p = 0,999) a 17,4 (conformal, α = 6,25 %); la media, la escala y la precisión no cambian (el ajuste es el mismo, salvo ruido de redondeo). Las 15 buenas y las 6 malas de `data/real` mantienen su veredicto con `python -m golillas` (15 aprobadas, 6 retiradas; la mala más cercana puntúa 72,0). Se regenera con `python scripts/calibrar_inspector.py`. La clásica de e13 usa solo la distancia, no este umbral; `Mahalanobis(umbral="hotelling")` queda para reproducir e06 a e11. Con tan pocas buenas, 6,25 % es la falsa alarma esperada en planta: con más piezas patrón baja (α = 1/(n+1)).

Volver al [árbol](../arbol.md).
