# Metodología

Este documento fija qué se va a medir, con qué datos y cuándo se da por buena una variante. Una variante es el modelo original después de comprimirlo de una manera concreta. Se escribió el 28 de diciembre de 2026, antes de entrenar ninguna red de este repositorio, y los márgenes están también en [`configs/quality/`](../configs/quality), que es lo que lee el programa.

Antes hubo una exploración, hecha fuera de este repositorio, con una o pocas semillas y siempre con los datos de validación. Sirvió para elegir las preguntas y los márgenes. Aquí se cuenta en palabras lo que apuntaba, sin cifras, porque un resultado de este proyecto tiene que llevar la orden, el commit, las semillas y la huella de los datos con que se obtuvo, y aquellos no los llevan todos.

**Qué hace ya el programa.** Juzga medidas de acierto o fallo con la prueba de Tango, guarda la llave de la partición de prueba y entrena un control para cada variante que entrena. Las medidas continuas, el límite por clase o por cliente y la comparación con los métodos sencillos están descritos aquí y todavía no están programados: si una política los pide, `edgeforge compare` se niega antes de entrenar.

## 1. Modelos

Los nombres en letra de código son los que usan el programa, los archivos TOML y las tablas. Quedan fijos desde ahora.

| Familia | Modelo | Parámetros | Método sencillo que debe superar |
|---|---|---|---|
| `vision` | `resnet18-half`: ResNet-18 con la mitad de canales, entrenada aquí | 2,8 M | responder siempre la clase más frecuente (`majority-class`) |
| | `mobilenetv2`, entrenada aquí; es la difícil, por sus convoluciones separables, que calculan cada canal por su lado | 2,2 M | el mismo |
| | `resnet18-eighth`, la red pequeña que aprende de otra mayor | 0,18 M | la misma red entrenada sola |
| `series` | `patchtst`, un transformer que trocea la serie en parches ([Nie et al.](https://arxiv.org/abs/2211.14730)): lee 336 horas y predice 96 | 0,92 M | repetir la semana anterior (`weekly-naive`) y un ajuste lineal (`linear`) |
| | `patchtst-small`, la red pequeña que aprende de la anterior | 0,12 M | la misma red entrenada sola |
| `language` | [`smollm2-135m`](https://huggingface.co/HuggingFaceTB/SmolLM2-135M), descargado | 134,5 M | la frecuencia de cada palabra (`word-frequency`) |
| | [`smollm2-360m`](https://huggingface.co/HuggingFaceTB/SmolLM2-360M), solo para la hipótesis H13 | 361,8 M | |
| | [`pythia-160m-20k` y `pythia-160m-143k`](https://huggingface.co/EleutherAI/pythia-160m), dos momentos de un mismo entrenamiento, solo para H2 | 160 M | |
| `synthetic` | `tiny` y `tiny-attention`, con imágenes inventadas | 1.364 y 9.732 | responder siempre la misma clase (`majority-class`) |
| `synthetic_text` | `tiny-text`, con textos de un idioma inventado | 11.680 | la frecuencia de cada palabra (`word-frequency`) |

Las dos últimas familias comprueban el programa y no sacan conclusiones. Las otras tres están por construir.

**El ajuste lineal** predice las 96 horas como una combinación fija de las 336 anteriores, después de restar la media de la ventana. Se resuelve por mínimos cuadrados, y su única constante, la que evita pesos enormes, se elige con los dos últimos meses de 2013. No tiene semilla. En la exploración ganó a DLinear, una red de una sola capa que suele usarse como referencia en este tipo de datos, y por eso ocupa su sitio.

## 2. Datos y particiones

| Conjunto | Entrenamiento | Validación | Prueba | Licencia |
|---|---|---|---|---|
| [EuroSAT RGB](https://github.com/phelber/EuroSAT), imágenes de satélite de 64×64 en 10 clases | 16.200 | 5.400 | 5.400 | MIT |
| [Electricidad de UCI](https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014), consumo por hora de cada cliente | 2012 y 2013 | enero a junio de 2014 | julio a diciembre de 2014 | CC BY 4.0 |
| [WikiText-2](https://huggingface.co/datasets/Salesforce/wikitext), artículos de Wikipedia en inglés | la partición oficial, para calibrar y ajustar | la oficial | la oficial | CC BY-SA 3.0 y GFDL |
| [LAMBADA](https://huggingface.co/datasets/cimec/lambada), acertar la última palabra de un pasaje | no se usa | 4.869 | 5.153 | CC BY 4.0 |
| [BLiMP](https://huggingface.co/datasets/nyu-mll/blimp), parejas de frases con una sola correcta: 67 fenómenos gramaticales con 1.000 parejas cada uno | no se usa | las 75 primeras parejas de índice par de cada fenómeno (5.025) | las 75 primeras de índice impar | CC BY 4.0 |

EuroSAT no trae una partición oficial: se usa la que publica [`timm/eurosat-rgb`](https://huggingface.co/datasets/timm/eurosat-rgb). Los datos no están en el repositorio. Cada familia declara los suyos, con su dirección, su tamaño, su huella y su licencia, y `edgeforge fetch` los descarga y comprueba la huella.

- **Series.** Se predice una vez al día, a medianoche, para cada cliente. El error se mide sobre su consumo normalizado con la media y la desviación de 2012 y 2013.
- **WikiText-2.** Se usan 48 ventanas de 2.048 palabras repartidas por todo el texto y no las 48 primeras, que tocan menos de la mitad de los artículos. Importa porque el intervalo sale de volver a sortear artículos, y con pocos sale peor.

Cada parte de los datos sirve para una sola cosa: con **entrenamiento** se entrena y se calibra, con **validación** se elige y la **prueba** se abre una vez, al final. Calibrar es pasar unos cuantos ejemplos por la red para saber entre qué valores se mueve cada capa. Las escalas, los márgenes, las capas que se quedan en más bits y el motor se deciden antes de abrir la prueba.

### Lo que hay que vigilar

- **El filtro de clientes mira solo 2012 y 2013.** Descartar a los que tienen muchos ceros mirando también 2014 usaría la prueba para elegir los datos.
- **La primera ventana de validación usa contexto de 2013.** Es legítimo, porque es pasado; lo que se predice cae siempre en la partición que toca, y una prueba lo comprobará con fechas.
- **Todos los clientes comparten los mismos meses.** El intervalo dice cuánto cambiaría el resultado con otros clientes, no con otro semestre.
- **EuroSAT recorta varias imágenes de una misma escena** y no trae coordenadas, así que no se puede separar por zona. Comparar variantes de una misma red sigue siendo válido; la exactitud absoluta puede ser optimista.
- **El modelo de lenguaje pudo ver estos textos al entrenarse.** Afecta igual al original y a sus variantes, y por eso no se afirma nada de su calidad absoluta.
- **Chronos no puede ser maestro ni referencia de las series.** Es un modelo ya entrenado con la electricidad de UCI, según [su artículo](https://arxiv.org/abs/2403.07815), y enseñaría lo que ya ha visto.

## 3. Medidas y márgenes

| Familia | Medida que decide | «Equivalente» | «Aceptable» | Además | Solo informan |
|---|---|---|---|---|---|
| `vision` | exactitud (`accuracy`) | 0,5 puntos | 1 punto | gana a `majority-class`; ninguna clase pierde más de 5 puntos | `accuracy-altered` |
| `series` | error absoluto medio, en relación con el del original (`mae`) | 1 % | 2 % | gana a `weekly-naive` y a `linear`; ningún cliente empeora más de un 5 % | `mase` |
| `language` | logaritmo de la probabilidad que da a cada palabra de WikiText-2 (`wikitext-2`) | 0,01 nats | 0,03 nats | gana a `word-frequency`; en BLiMP (`blimp`), la probabilidad media de la frase correcta baja menos de 0,5 puntos | `lambada` |

«Aceptable» es la puerta: lo que no demuestre que pierde menos no se publica. «Equivalente» es una etiqueta del informe para lo que pierde todavía menos; en BLiMP son 0,25 puntos.

No hay una norma que fije estos números. Son decisiones de este proyecto, y salen de aquí:

- **Una referencia de fuera.** [MLPerf Inference](https://github.com/mlcommons/inference_policies/blob/master/inference_rules.adoc) pide conservar el 99 % de la calidad del original y, en algunos modelos, el 99,9 %. Un punto de exactitud sobre una red que acierta más del 90 % queda cerca de lo primero. EdgeForge no sigue el protocolo de MLPerf y no afirma cumplirlo.
- **0,03 nats** son un 3 % de perplejidad, que es entre cuántas palabras duda de media el modelo; 0,01 nats, un 1 %. Un nat es la unidad de información del logaritmo natural.
- **Que los datos lleguen para demostrarlo.** Con 5.400 imágenes, un error del 5 % y un 80 % de probabilidad de aceptar un modelo que no pierde nada, se puede demostrar un margen de un punto si cambian menos del 8,7 % de las respuestas, y uno de medio punto si cambian menos del 2,2 %. Son cuentas con la fórmula del apartado 4, no una medida.
- **La media esconde al que sale peor.** En la exploración, una red podada cumplía de media y empeoraba mucho a un cliente. Por eso el peor cliente y la peor clase tienen su propio límite.

**BLiMP se mide con probabilidades y no con aciertos.** Para cada pareja, `p = 1 / (1 + exp(−m))`, donde `m` es el logaritmo de la probabilidad de la frase correcta menos el de la otra. Mide lo mismo que contar aciertos y con mucho menos ruido: contando aciertos en 5.025 parejas, un modelo que casi no pierde se quedaría sin demostrarlo. El informe enseñará las dos cosas.

Otras medidas se enseñan siempre y no deciden: cuántas respuestas cambian, cuánto se separan las probabilidades de las dos versiones, la exactitud con las mismas imágenes más claras, más oscuras y con ruido (`accuracy-altered`), el error de las series dividido entre el de un método ingenuo (`mase`), LAMBADA y la clase, el cliente o el fenómeno que peor sale.

La fidelidad numérica tampoco decide. El SQNR mide en decibelios cuánto se parece una salida a otra; por debajo de 20 dB respecto a lo que el archivo debe contestar, el motor está calculando otra cosa, la variante queda como `wrong` y no se juzga su calidad.

Cambiar un margen después de abrir la prueba invalida el resultado. El programa lo impide: el registro que da la llave guarda la huella de la política.

## 4. Cómo se decide

**La diferencia se mira ejemplo a ejemplo.** El original y la variante contestan a los mismos `n` ejemplos. `b` son los que solo acierta la variante, y `c`, los que solo acierta el original; se pierde `d = (c − b) / n`. Restar dos medias tiraría esa información y necesitaría muchos más ejemplos.

**Acierto o fallo.** La prueba de [Tango](https://www.site.uottawa.ca/~nat/Courses/csi5388/Tango.paired.pdf) para proporciones emparejadas pregunta si los datos permiten descartar que se pierda un margen `Δ`:

```text
Z(Δ) = (b − c + nΔ) / √( n·(2q − Δ(Δ + 1)) )

q = (√(B² − 4AC) − B) / 2A      A = 2n      B = −b − c − (2n − b + c)·Δ      C = c·Δ·(Δ + 1)
```

El intervalo de la pérdida son los `Δ` que no se pueden descartar por ninguno de los dos lados, los que dan `|Z| < 1,645`. Es un intervalo del 90 %, que deja un 5 % de error en cada extremo. Con él hay tres respuestas y no dos:

| Respuesta | Cuándo | Código |
|---|---|---|
| `accepted` | el extremo superior queda por debajo del margen | 0 |
| `rejected` | el extremo inferior queda por encima del margen | 1 |
| `insufficient` | el margen cae dentro del intervalo: faltan ejemplos, y el registro dice cuántos harían falta | 2 |

No se usa la versión corta de la fórmula, que suma 1,645 errores estándar a la diferencia: cuando cambian pocas respuestas, que es lo normal en INT8, acepta más del 5 % de los modelos que están justo en el margen.

**Medidas continuas** (error de una predicción, logaritmo de una probabilidad). Se vuelven a sortear 10.000 veces los grupos enteros, clientes o artículos, y se mira el extremo superior del intervalo del 90 %. Se sortean grupos y no ejemplos sueltos porque dos ventanas vecinas del mismo cliente se parecen, y contarlas como independientes daría un intervalo demasiado estrecho.

**El peor grupo tiene un límite y no una prueba.** Se mira lo que ha perdido el que más pierde, tal como sale. Entre más de trescientos clientes, el peor lo es en parte por azar, y pedir una demostración para cada uno dejaría todo en `insufficient`. El informe lo enseña junto al peor de su control.

**Cada variante que entrena lleva un control**: la misma red, desde el mismo punto, con los mismos pasos y los mismos datos en el mismo orden, sin la técnica. Volver a entrenar ya mejora una red, y sin el control ese mérito se lo llevaría la técnica. El programa lo entrena sin que nadie lo pida, y las técnicas que parten del mismo sitio con los mismos pasos comparten uno.

**La prueba final.** Se juzgan como mucho tres candidatas por familia, y el 5 % de error se reparte entre ellas. Una candidata es un archivo en un motor con unas opciones, porque el mismo archivo puede contestar otra cosa en otro motor; cada semilla da un archivo distinto y cuenta aparte. Los controles no cuentan, porque nadie puede elegirlos. Antes de abrir los datos, el programa escribe en `results/holdout/<familia>.json` las candidatas, el original, la huella de los márgenes y el número de ejemplos. Con ese registro escrito, repetir la misma pregunta está permitido y cambiarla, no. El proceso que contesta vuelve a leer el registro: una llave hecha a mano no abre nada.

**Dos centinelas** vigilan la propia puerta en cada cambio del código: una copia del original tiene que pasar, y un modelo con las escalas de los pesos multiplicadas por cuatro tiene que quedarse fuera.

## 5. Hipótesis

Cada una se escribió antes de medirla en este repositorio, con lo que obligaría a publicar lo contrario.

**La regla es la misma en todas.** Cada fila compara dos cosas con los mismos ejemplos y pone un límite a su diferencia. Si el intervalo del 95 % cae entero del lado que dice la hipótesis, se cumple; si cae entero del otro, falla; si contiene el límite, no se distingue.

- Con varias semillas se calculan dos intervalos y manda el más ancho: el que sale de las semillas, que dice cuánto depende el resultado de la suerte al entrenar, y el que sale de sortear ejemplos, clientes o artículos. Se publican los dos, con la media, la desviación y los valores sueltos.
- Con tres semillas el primer intervalo mide 2,5 desviaciones a cada lado; con cinco, 1,2. Se usan cinco donde da tiempo, y no se añaden después de mirar.
- Son quince preguntas sobre los mismos datos de validación, sin corregir por ello: sirven para explorar. Lo único que confirma algo es la prueba final.

Las abreviaturas de la tabla: W8A8 es calcular con pesos y activaciones de 8 bits, y W4A8, con pesos de 4; QAT es entrenar simulando ya el redondeo; bajo rango es cambiar una matriz por el producto de dos más finas; VNNI son las instrucciones del procesador que multiplican enteros de 8 bits.

| | Hipótesis | Falla si | Qué apuntaba la exploración |
|---|---|---|---|
| H1 | FP8 supera a INT8 en las activaciones del modelo de lenguaje, y no en la red de imágenes | en la red de imágenes pierde menos FP8, o en lenguaje no pierde menos que el mejor INT8 | se cumplía en imágenes; en lenguaje solo se vio en la salida numérica |
| H2 | Un modelo entrenado con más datos por parámetro sufre más con INT4 | lo que pierde Pythia-160m no crece del paso 20.000 al 143.000 | sin medir. Dos momentos de un modelo apoyan o desmienten; no demuestran una regla |
| H3 | Poner pesos sueltos a cero no acelera ningún motor denso, ni con un 90 % de ceros | algún motor tarda menos | se cumplía en una sola matriz |
| H4 | Podar canales y ajustar no gana a entrenar la red pequeña desde cero con el mismo gasto total | gana por más de 0,3 puntos en dos de tres tamaños | se cumplía con una semilla |
| H5 | Bastan 128 ejemplos al azar para calibrar; con una sola clase se puede perder calidad | pasar a 512 mejora más de lo que varía entre sorteos, o ninguna clase usada sola quita más de 1 punto | se cumplía; de las diez clases solo una hacía daño |
| H6 | QAT no compensa con W8A8 y sí con W4A8, frente a un control con las mismas épocas | con W8A8 mejora al control más de 0,2 puntos, o con W4A8, menos de 1 | sin decidir: faltaba comparar con el control |
| H7 | Con el tamaño de INT8, el bajo rango pierde en todas las familias | alguna familia pasa la puerta | se cumplía |
| H8 | Normalizar cada ventana hace que la estación en que se calibra no importe | la diferencia entre estaciones es igual con y sin normalizar | **fallaba**: la estación no importaba en ningún caso. No se repite |
| H9 | El SQNR de la salida predice cuánta calidad se pierde | la correlación de Spearman, que mira solo el orden, queda por debajo de 0,7. Hacen falta doce variantes por familia, todas sin entrenar | muy alta en imágenes y justa en series |
| H10 | Una red pequeña que aprende de otra mayor gana a la misma red entrenada sola con igual gasto | no gana en ninguna de las duraciones probadas | en imágenes ganaba con tres semillas; en series, sin medir |
| H11 | INT8 baja siempre el tamaño y la memoria, y el tiempo solo con VNNI y matrices grandes | baja el tiempo también en `mobilenetv2` o sin VNNI, o suben el tamaño o la memoria | apoyada por una red parecida, que iba más lenta en INT8 |
| H12 | `patchtst` aguanta un 80 % de ceros en bloques de 1×4 si se vuelve a entrenar | el error sube más de un 2 % frente al control | se cumplía de media, pero un cliente empeoraba más de lo que admite la puerta |
| H13 | El daño de INT4 baja al crecer el modelo dentro de la misma familia | el modelo de 360 M no pierde menos que el de 135 M | sin medir. Dos tamaños apoyan o desmienten |
| H14 | Un producto de matrices escrito en C++20 para bloques de 1×4 acelera `patchtst` 1,2 veces o más frente al mejor motor | el intervalo de la razón queda por debajo de 1,2 | sin medir |
| H15 | Cambiar de motor en FP32 mueve la calidad menos que el margen «equivalente» | entre dos motores, el intervalo de la diferencia no cabe en ese margen | sin medir |

Un resultado que contradiga una hipótesis se publica igual que uno que la apoye, con su intervalo.
