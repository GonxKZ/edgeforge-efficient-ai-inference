# Arquitectura

EdgeForge es un solo paquete de Python, `edgeforge`, con un módulo en C++20 para medir el tiempo. Este documento cuenta qué hace cada parte, por qué están separadas así y qué queda en el disco. Cómo se añade una pieza está en [desarrollo](desarrollo.md), y qué se mide y con qué márgenes, en la [metodología](metodologia.md).

## Qué pasa al comparar

![Módulos de EdgeForge y el camino principal entre ellos](diagramas/modulos.svg)

El diagrama enseña el camino principal. No dibuja `contracts`, que importan todos, ni los archivos sueltos de la raíz del paquete, ni los usos menores: las transformaciones, por ejemplo, también abren y guardan pesos con `store`. `edgeforge compare` hace esto:

1. **Lee dos archivos TOML**, el experimento y los márgenes. Una clave que nadie espera es un error, igual que un nombre que no existe, y se sabe antes de entrenar.
2. **Consigue los pesos** de cada red: los descarga o los entrena, una vez para cada semilla.
3. **Aplica las transformaciones**, que cambian los pesos: podar, por ejemplo. Si una entrena, el programa entrena también su **control**, la misma red con los mismos pasos y los mismos datos, sin la técnica.
4. **Escribe el archivo del motor** con una receta. La receta nunca entrena: como mucho calibra, es decir, pasa unos ejemplos de entrenamiento por la red para saber entre qué valores se mueve cada capa.
5. **Abre cada celda en su propio proceso.** Una celda es un archivo en un motor, en un dispositivo, con un tamaño de lote. La primera vez se abre con la traza encendida: el proceso compara lo que contesta con lo que el archivo debe contestar y lee del motor qué ejecutó. Si la respuesta tiene sentido, otro proceso sin traza contesta a todos los ejemplos.
6. **Decide** con las respuestas emparejadas, escribe los registros y enseña la tabla.

Cuatro reglas sostienen ese recorrido:

- **Todo se guarda por su huella.** Lo que se construye vive en una carpeta que se llama como su SHA-256, y abrirla comprueba cada byte. Una tanda cortada sigue donde iba, porque lo ya hecho se encuentra por la huella de cómo se hizo.
- **Un proceso por celda.** Si un motor se cae, muere su proceso y las demás celdas siguen. También permite medir la memoria de cada uno sin mezclarla.
- **Un fallo es un resultado.** Que una receta no construya o que un motor rechace un archivo se guarda con su mensaje y sale en la tabla.
- **La fidelidad va antes que la calidad.** Un motor que no contesta lo que dice el archivo queda como `wrong` y no se le pregunta nada más.

## Módulos

```text
src/edgeforge/
  contracts/      los tipos que comparten todos; solo importa NumPy
  registry.py     encuentra familias, transformaciones, recetas y motores por su carpeta
  serde.py        JSON y TOML a contratos y al revés; una clave que nadie espera es un error
  settings.py     las tres carpetas: datos, almacén y resultados
  provenance.py   orden, commit, versiones, equipo y duración, sin datos personales
  results.py      registros ligeros en JSON
  data.py         descarga y comprueba los datos que declara cada familia
  ort.py          el único archivo que toca la parte sin tipos de ONNX Runtime
  store/          pesos y archivos de motor por su huella
  families/       un modelo con sus datos y sus medidas
  transforms/     cambian los pesos
  recipes/        escriben el archivo de un motor
  engines/        ejecutan ese archivo y cuentan qué ejecutaron
  quantize/       escalas, calibración, escritor de INT8 y simulador
  export/         de PyTorch a ONNX, con los nombres de las capas
  training/       el único bucle de entrenamiento
  worker/         el proceso que abre una celda; una operación por archivo
  quality/        pruebas emparejadas, puerta y llave de la partición de prueba
  experiment/     de un archivo TOML a los registros y la tabla
  cli/            una orden por archivo
native/
  measure/        el cronómetro, con sus pruebas
```

Las fronteras responden a algo concreto:

| Frontera | Motivo |
|---|---|
| Transformación y receta | La primera cambia el modelo y la segunda no. Todo lo que sale de una transformación que entrena se marca como `different_model`, y así un modelo reentrenado no se confunde con el original en más bits o en menos |
| Receta y motor | Un mismo archivo se prueba en varios motores, y se ve si es el archivo o el motor el que falla |
| Las dos mitades de una familia | El proceso que mide un motor necesita los datos y la medida de calidad, pero no PyTorch, que ocuparía memoria y arrancaría hilos. `ModelFamily` no lo importa; `Network`, sí |
| `quantize` y las recetas | Las escalas las usan la calibración, el simulador y el escritor. Van en un diccionario con el nombre de cada capa en PyTorch, que no depende de ningún archivo |
| `quality` y todo lo demás | La puerta solo lee tablas de respuestas. Una decisión se puede repetir sin el modelo y sin el motor |
| `experiment` y `worker` | Quien decide el orden y reparte el trabajo no puede ser el proceso que se mide |

## Quién puede importar a quién

- `contracts` solo importa la biblioteca estándar y NumPy.
- `quality` y `worker` nunca importan `torch`. Los motores tampoco, salvo los dos que se llamen `pytorch` y `tensorrt`.
- Un motor no importa familias, recetas ni transformaciones, y `quality` no importa ningún componente.
- Ningún componente importa a otro de su misma clase, excepto las recetas de ONNX, que pueden partir de `onnx_float`. Si dos necesitan lo mismo, baja a `quantize`, `export`, `training` o `store`.

`tests/test_imports.py` lee cada archivo y lo comprueba. Otra prueba abre una celda de ONNX Runtime en un proceso limpio y mira que no se hayan cargado `torch` ni `onnx`.

## Los contratos

Un contrato es un tipo sin comportamiento o una lista de métodos que alguien promete tener. Están en `src/edgeforge/contracts/` y son lo único que dos módulos necesitan saber uno del otro:

| Contrato | Qué promete |
|---|---|
| `ModelFamily` y `Network` | qué redes hay, con qué datos se calibran y cómo se puntúan sus respuestas; cómo se construyen, se entrenan y se exportan |
| `Transform` | de unos pesos a otros. Dice si cambia el modelo, si mira datos de calibración y cuál es su control |
| `Recipe` | de unos pesos al archivo que lee un motor, con la cuenta de lo que cuantizó y lo que dejó fuera |
| `Engine` y `Session` | abrir ese archivo, contestar y decir qué núcleos corrieron, leído del propio motor |
| `Checkpoint` y `Artifact` | lo que queda en el disco, con la huella de cada archivo |
| `QualityTable`, `GatePolicy` y `GateDecision` | qué contestó un modelo a cada ejemplo, con qué márgenes se juzga y qué se decidió |

Cada componente vive en una carpeta con un `plugin.py` que dice quién es sin cargar su biblioteca. El registro las recorre, y por eso no hay ninguna lista central que tocar.

## Qué ejecutó cada motor

`edgeforge` no se fía de lo que se pidió. El motor cuenta qué núcleo hizo cada operación y en qué tipo, y la celda se clasifica así:

| Resultado | Qué pasó |
|---|---|
| `native` | al menos el 95 % de las operaciones pesadas se hicieron en el tipo pedido |
| `partial` | entre el 5 y el 95 % |
| `converted` | menos del 5 %: el motor calculó en otro tipo y no avisó |
| `unverified` | contesta bien, pero el motor no dice en qué tipo |
| `wrong` | contesta, y no lo que dice el archivo; por ejemplo, porque un número no cabe en 16 bits y sale infinito, aunque solo pase con un ejemplo de mil |
| `rejected` | no se pudo construir o abrir; el mensaje dice por qué |
| `crashed` | el proceso murió |
| `untested` | falta su biblioteca en este equipo |
| `simulated` | lo calculó PyTorch imitando la aritmética: vale para la calidad y no para la velocidad |

Las operaciones pesadas son las convoluciones, los productos de matrices y la atención. Las que el propio archivo deja en coma flotante no cuentan en contra del motor. Si una celda se para después de la traza, su fila conserva los núcleos y los decibelios que ya se habían leído.

La respuesta que un archivo debe dar viaja con él. `reference.npz` trae dieciséis entradas, lo que contestan esos mismos pesos en FP32 y, si hay algo cuantizado, lo que PyTorch calcula con las mismas escalas. Contra eso se juzga al motor: un modelo con pocos bits puede alejarse mucho del original en un motor que funciona perfectamente.

No es una precaución de más. VNNI son las instrucciones que suman los productos de 8 bits en 32. Donde faltan, ONNX Runtime suma dos productos en 16 bits, los más grandes no caben y contesta otra cosa sin avisar: el mismo archivo que en un procesador llegaba a 34 dB se quedaba en 15 en otro. Se vio porque la celda salió `wrong`. Ahora EdgeForge pide en esos procesadores otras instrucciones, más lentas y exactas.

## Qué queda en el disco

Tres carpetas, y cada una se puede cambiar con una variable de entorno:

| Variable | Sin ella | Qué guarda |
|---|---|---|
| `EDGEFORGE_DATA` | `.edgeforge/data` | los datos descargados, tal como vienen |
| `EDGEFORGE_STORE` | `.edgeforge/store` | pesos y archivos de motor |
| `EDGEFORGE_RESULTS` | `results` | registros ligeros |

`EDGEFORGE_HOME` cambia el `.edgeforge` de las dos primeras. No hay más configuración global.

**En el almacén** cada elemento es una carpeta con el nombre de su huella, sus archivos y un `manifest.json`. La huella cubre los archivos y todo lo que el manifiesto dice del modelo; quedan fuera el nombre de la variante, dónde está y cuándo se hizo. En `keys/` hay una nota por cada forma de construir algo, con la huella de lo que salió; dentro de esa clave va la **revisión** del componente y la de la familia, así que subirla obliga a construir de nuevo. Una nota vacía, que es lo que puede dejar un apagón, vale lo mismo que ninguna. `training/` guarda la curva de cada entrenamiento.

**En los resultados** cada experimento tiene su carpeta:

```text
results/<experimento>/
  experiment.json   lo que se pidió
  cells.json        qué corrió en cada celda, con su fidelidad y su procedencia
  decisions.json    qué se decidió, contra quién y con qué márgenes
  answers/*.npz     la respuesta a cada ejemplo: con ellas se repite la decisión sin el modelo
  training/*.json   cómo se entrenó cada red
  report.md         la tabla
```

La procedencia lleva la orden, el commit, si el código tenía cambios, las semillas, la huella de los datos, las versiones, el procesador, la gráfica y la duración. Las rutas se escriben desde la carpeta de trabajo, y de las de fuera solo queda el nombre final.

`results/holdout/<familia>.json` es el registro de la partición de prueba, y la única llave para abrirla.

## De qué no se fía

Un modelo, unos datos o un archivo de configuración pueden venir de cualquiera:

- **Pesos.** Solo se leen de `safetensors`, que no ejecuta nada al abrirse. Los `.npz` se leen sin admitir objetos de Python.
- **Rutas.** Un manifiesto no puede apuntar fuera de su carpeta, y un nombre del almacén tiene que ser un SHA-256. Una carpeta con algo que su manifiesto no nombra no se abre: un ONNX puede leer los pesos de otro archivo, y cambiarían sin que cambiara ninguna huella.
- **Descargas.** Solo por HTTPS, también después de una redirección, con el tamaño y la huella escritos de antemano. Lo que no coincide no llega a quedarse en el disco.
- **Configuración.** TOML y JSON entran por `serde.py`, que rechaza las claves de más y los valores que no encajan.
- **Procesos.** Cada uno arranca con su propia carpeta temporal, que se borra aunque muera, sin las rutas de bibliotecas del sistema y sin buscar módulos en la carpeta de trabajo. Lo que una biblioteca escriba por pantalla no se mezcla con las respuestas. Lo que está a medias se borra también con Ctrl+C y con SIGTERM, que es lo que mandan `timeout` y `docker stop`.

`.semgrep/rules.yaml` convierte varias de estas normas en reglas que revisan cada cambio: prohíbe `pickle`, `torch.load` sin `weights_only=True`, dar órdenes a un intérprete de comandos y descargar sin huella.
