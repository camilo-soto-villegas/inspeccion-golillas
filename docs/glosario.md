# Glosario

| Término | Qué significa aquí |
|---|---|
| **Golilla** | Arandela plana: un anillo de metal con un agujero al centro. |
| **ADR** | *Architecture Decision Record*: una nota corta que dice qué se decidió, entre qué opciones, con qué criterio y con qué evidencia. |
| **Segmentar** | Separar la pieza del fondo: cada píxel queda marcado como "golilla" o "fondo". |
| **IoU** | Cuánto coincide una segmentación con la verdad: área común dividida por el área total de ambas. 1 = idénticas. |
| **Subpíxel** | Ubicar un borde con más precisión que el tamaño de un píxel, interpolando dónde cambia el brillo. |
| **RANSAC** | Ajuste que prueba muchos círculos con 3 puntos al azar y se queda con el que más puntos explica. Así ignora la muesca o el corte. |
| **Rasgo** | Un número que describe la pieza (por ejemplo, cuánto se desvía el contorno de un círculo). |
| **AUC** | Qué tan bien un número separa malas de buenas: 1 = perfecto, 0,5 = al azar. |
| **MAD** | Desviación mediana absoluta: una medida de dispersión que no se deja engañar por valores raros. |
| **Mahalanobis** | Distancia de una pieza al "centro" de las buenas, que tiene en cuenta cómo varían juntos los rasgos. |
| **Hotelling** | Umbral para Mahalanobis que corrige por haber calibrado con pocas piezas (15 buenas). |
| **Dejando una fuera (LOO)** | Se calibra con 20 fotos y se prueba en la que quedó fuera; se repite 21 veces. Mide cómo le iría con fotos nuevas. |
| **Resustitución** | Probar con las mismas fotos con que se calibró. Siempre sale optimista. |
| **Giros exactos (D4)** | Las 8 versiones de una foto girada en 90° y en espejo: no se interpola ningún píxel. |
| **Sintéticas** | Fotos de golillas generadas por computador, con defectos y verdad exacta conocida. |
| **Sim2real** | La diferencia entre lo que funciona en sintéticas y en fotos reales. |
| **Falsa alarma** | Una golilla buena que el sistema manda a retirar. |
| **Encoder** | Sensor en el rodillo de la cinta que cuenta cuánto avanzó, en décimas de milímetro. |
| **Resbalamiento** | La pieza avanza un poco menos que la cinta (vibración, roce). |
| **PatchCore** | Detección de anomalías con una red neuronal: guarda trozos de imágenes buenas y marca lo que no se parece a ninguno. |
| **Demostrar cumplimiento** | Que la cota superior unilateral del 95 % de una tasa de error, medida en una prueba sellada de una población declarada, quede bajo el requisito ([ADR 0024](adr/0024-v8-demostrar-cumplimiento-y-alcance.md)). No es certificar: eso exigiría además R&R, metrología y estabilidad. |
| **Cota unilateral del 95 %** | El valor que la tasa real no supera con 95 % de confianza. Con 0 perdidas de 149 queda en 1,99 %; de ahí sale el 149. |
| **Plan (n, c)** | Revisar n malas y aceptar el inspector si pierde c o menos. El 149 es el plan con c = 0. |
| **Curva OC** | La probabilidad de que un inspector pase un plan, según su no detección real. Muestra el riesgo del cliente y el del fabricante. |
| **Riesgo del cliente y del fabricante** | Aceptar un inspector que no cumple, y rechazar uno que sí cumple. |
| **SPRT calibrado** | La prueba secuencial con límites ajustados para que sus riesgos reales, calculados de forma exacta, no pasen de los nominales. |
| **No evaluable / sin umbral** | Estados de decisión ([#2](https://github.com/camilo-soto-villegas/inspeccion-golillas/issues/2)): una pieza que no se pudo medir, o un inspector sin umbral calibrado. En ninguno de los dos se aprueba la pieza. |
| **Plazo** | El tiempo que tiene la visión para decidir antes de que la pieza llegue al soplador: distancia cámara-soplador dividida por la velocidad de la cinta. Si decide tarde, la pieza pasa ([ADR 0028](adr/0028-sistema-simulado.md)). |
| **Capacidad** | Cuántas piezas por segundo procesa la visión. Con N procesos en paralelo es N dividido por la latencia; si llegan más piezas, se arma una cola. Más procesos suben la capacidad, no el plazo. |
| **Latencia p95** | El tiempo por pieza que el 95 % de las piezas no supera. Para el plazo importa más que la mediana, porque una pieza lenta también llega tarde. |
| **Híbrido (fusión Bonferroni conformal)** | Varios detectores juntos: cada uno con su umbral conformal a α/K (K detectores), y la pieza se retira si cualquiera la marca o no la puede medir. Así el falso rechazo total queda acotado por α, en promedio ([ADR 0027](adr/0027-fusion-y-forma.md)). |
| **Observable** | Un defecto es observable para un modelo si sigue visible en la imagen que el modelo recibe, después de reducirla y recortarla ([ADR 0026](adr/0026-observabilidad-protrusion.md)). |
| **Exploratorio** | Un análisis que explica o sugiere, pero no demuestra, porque usa datos ya vistos o hipótesis formadas después de mirarlos. |
| **Re-medición** | Volver a medir con los mismos datos y un protocolo corregido. Sirve para comparar métodos, no como prueba ciega nueva ([ADR 0029](adr/0029-e13-v8-remedicion.md)). |

Volver al [índice](README.md).
