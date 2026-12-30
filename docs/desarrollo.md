# Desarrollo

Cómo se prepara el entorno, qué se comprueba y cómo se añade una pieza. Por qué el código está repartido así se cuenta en la [arquitectura](arquitectura.md).

## Preparar el entorno

Hace falta Linux en un procesador x86-64, [uv](https://docs.astral.sh/uv/) 0.12 o posterior y un compilador de C++20. `uv` trae Python 3.12 si no está. Algunas comprobaciones piden algo más:

| Para | Además |
|---|---|
| `make native` y `make tidy` | CMake 3.28, Ninja, `g++` y `clang++` |
| `make instructions`, `make tidy` y una prueba de `make test`, que sin él se salta | Valgrind |
| `make findings` y su prueba, que sin él se salta | jq |
| `make security` y `make image` | Docker, para usar Gitleaks, Semgrep, Trivy, actionlint y hadolint sin instalarlos |

```sh
make setup
make check
```

Hay dos perfiles que no pueden estar a la vez en un entorno, porque PyTorch y ONNX Runtime son otros paquetes: `cpu`, que es el que instala `make setup` (unos 2 GB), y `cuda`, con TensorRT y las bibliotecas de NVIDIA (unos 11 GB), que se instala con `uv sync --locked --extra cuda`. El CI y la imagen solo usan el primero.

Los datos, el almacén y los resultados van a `.edgeforge/` y `results/`, dentro de la carpeta de trabajo. Se cambian con las variables de entorno que enumera la [arquitectura](arquitectura.md#qué-queda-en-el-disco).

## Las comprobaciones

`make help` enseña todas las órdenes. El CI da estas mismas, así que lo que pasa aquí pasa allí.

| Orden | Qué mira | Dónde corre en GitHub |
|---|---|---|
| `make lint`, `make types`, `make tidy`, `make test` | formato, reglas, tipos de Pyright en modo estricto, `clang-tidy` y pruebas de Python | cada PR |
| `make native`, `make instructions` | las pruebas de C++ con ASan y UBSan, y con TSan, que buscan errores de memoria y de hilos; y cuántas instrucciones ejecuta lo que se cronometra | cada PR |
| `make readme` | las órdenes del README, desde una instalación limpia | cada PR |
| `make security` | contraseñas en el historial, código peligroso, dependencias con fallos conocidos, licencias y workflows. CodeQL solo corre en GitHub, y `make findings` decide con su informe | cada PR y una vez por semana |
| `make integration` | un entrenamiento reducido de cada familia | cada PR y cada noche |
| `make image` | la imagen: se construye, contesta sin red ni privilegios y no trae fallos graves con arreglo | cada PR y cada noche, porque la de partida también cambia |

Un PR no se fusiona hasta que pasa `required`, el último trabajo de `.github/workflows/ci.yml`, que depende de todos los demás.

### Pruebas

`tests/` copia la forma de `src/edgeforge/`: lo que prueba `engines/onnxruntime/` está en `tests/engines/onnxruntime/`. El nombre de cada prueba es una frase que dice qué tiene que pasar.

- **Sin marca**, una prueba corre en cada PR y no descarga nada ni necesita gráfica.
- `integration`: junta varias piezas o tarda más. Corre en cada PR, en un trabajo aparte.
- `data`: necesita los datos descargados. No corre nunca en GitHub.
- `gpu`: necesita CUDA. Tampoco.

Lo que no corre en GitHub se ejecuta en un equipo que lo tenga antes de abrir el PR, y su salida se pega en la descripción.

Cada prueba tiene cinco minutos. En un equipo lento o muy ocupado se quita ese límite:

```sh
uv run --no-sync pytest --timeout=0 tests/worker
```

**Las pruebas de contrato** están en `tests/test_components.py` y recorren el registro. Un componente nuevo las pasa todas sin que nadie las toque: un motor tiene que contestar bien con lotes de 1, 2 y 8 y negarse a dar cuentas sin traza; una receta, dejar sus escalas y dar el mismo archivo si se le pide lo mismo; una transformación, poder reconstruirse y decir su control; una familia, no abrir la partición de prueba sin llave ni entrenar o calibrar con los ejemplos que la juzgan.

## Añadir un componente

Los cuatro tipos funcionan igual: una carpeta con un `plugin.py` que se presenta, y el registro la encuentra. No hay ninguna lista que tocar. `edgeforge doctor` lo enseña en cuanto existe.

```python
from edgeforge.contracts.plugin import PluginKind, PluginSpec

PLUGIN = PluginSpec(
    kind=PluginKind.TRANSFORM,
    name="magnitude",  # igual que la carpeta
    summary="Unstructured pruning by magnitude, retrained with the mask fixed",
    target="edgeforge.transforms.magnitude.transform:create",
    requires=("torch",),
    revision=1,
    example={"transforms": [{"name": "magnitude", "parameters": {"zeros": 0.8}}]},
)
```

- `plugin.py` se lee al preguntar qué hay, así que no importa ninguna biblioteca. La función de `target` se carga solo cuando alguien usa el componente.
- `requires` son los módulos que tienen que estar instalados. Si falta uno, `doctor` lo dice y las pruebas de contrato se lo saltan.
- `revision` entra en la clave del almacén. **Súbela cuando la misma petición tenga que dar otro resultado**; si no, el almacén devolverá el de antes.
- `example` es lo que diría un experimento para usar el componente, además del nombre y la red. Con eso lo ejecutan las pruebas de contrato, con cada familia que no rechace.
- Los parámetros se leen con `serde.rebuild` sobre una `dataclass`, que rechaza las claves de más.
- `refuses` contesta por qué no se puede hacer lo que se pide, o `None`. Se pregunta antes de entrenar nada, así que tiene que ser barato.
- Un componente no importa a otro de su misma clase. Lo que necesiten dos baja a `quantize`, `export`, `training` o `store`.

### Un motor

Va en `src/edgeforge/engines/`. Copia la forma de `src/edgeforge/engines/onnxruntime/`.

1. `info` dice versiones, licencias, qué formatos lee, en qué dispositivos corre y si la telemetría está apagada.
2. `load` abre el archivo y se configura con lo que declara `artifact.declared`. Si la biblioteca calcula otra cosa por su cuenta, se corrige aquí. ONNX Runtime, por ejemplo, se equivoca sin avisar al multiplicar enteros en un procesador sin VNNI, y `src/edgeforge/ort.py` le pide que use otras instrucciones. Prueba también tu motor en uno de esos: Valgrind lo imita, y `tests/test_ort.py` enseña cómo.
3. `run` va de memoria del procesador a memoria del procesador, con las copias incluidas, porque eso es lo que se cronometra.
4. `report` lee del propio motor qué núcleo corrió y en qué tipo, nunca de lo que se pidió. Solo contesta en una sesión abierta con `trace=True`; en las demás lanza `TraceDisabled`. Si la biblioteca no lo cuenta, se dice con un informe sin operaciones pesadas y la celda sale `unverified`.
5. Si convierte el archivo en otro para esta máquina, pon `compiles=True` y hazlo en `prepare`. Corre en su propio proceso y el almacén guarda el resultado con una clave que incluye `info`: las versiones, la gráfica y su controlador tienen que estar ahí.
6. No importes familias, recetas ni transformaciones, ni `torch`.

En `example` va su entrada de `engines`; si solo corre en la gráfica, `{"device": {"kind": "cuda"}}`, y sus pruebas llevarán solas la marca `gpu`.

### Una familia

Va en `src/edgeforge/families/` y tiene dos mitades. Copia la forma de `src/edgeforge/families/synthetic/`, o de `src/edgeforge/families/synthetic_text/` si el modelo escribe palabra por palabra.

1. `family.py` no carga PyTorch: sabe leer los datos, calibrar y puntuar las respuestas de cualquier motor. `network.py` construye la red, la entrena y dice cómo se exporta.
2. **La primera red de `presets` es la pequeña.** Las pruebas de contrato la usan sin descargar nada.
3. Los datos se declaran en un `datasets.toml` dentro de la carpeta, con dirección, tamaño, huella, licencia y cita. `edgeforge fetch` los baja y `data.locate` los comprueba antes de cada uso. `write_sample` escribe una muestra inventada con la misma forma, para probar el código que lee los archivos.
4. `calibration` y `training_batches` salen solo de la partición de entrenamiento.
5. `evaluate` devuelve una fila por ejemplo, siempre en el mismo orden, y se niega a leer la partición de prueba sin su llave. `limit` toma siempre los mismos ejemplos, repartidos entre los grupos.
6. `graphs` da un ejemplo de cada entrada. Dos ejes libres no pueden medir lo mismo ni medir uno, y dos entradas no pueden ser el mismo tensor: el exportador se niega, porque el archivo saldría mal sin avisar.
7. Escribe sus márgenes en `configs/quality/` **antes de entrenar**, con el motivo en la [metodología](metodologia.md).

### Una receta

Va en `src/edgeforge/recipes/`. Recibe unos pesos y escribe el archivo de un motor; **nunca entrena**. Copia la forma de `src/edgeforge/recipes/onnx_static/`.

1. `refuses` dice qué precisiones no sabe hacer con esa familia.
2. `build` escribe en `request.workdir` y devuelve un `Artifact`. Si parte de ONNX, `request.base` ya trae el archivo en FP32 de los mismos pesos.
3. `quantized` y `skipped` reparten **todas** las capas, y cada una que se deja fuera lleva su motivo.
4. `declared` es lo que el motor tiene que calcular, y con eso se configura.
5. Si cuantiza, guarda las escalas en `quantization.npz` y añade a `reference.npz` lo que PyTorch contesta con ellas. Sin eso no se puede saber si un motor acierta.
6. La misma petición tiene que dar el mismo archivo, byte a byte, y sin rutas del equipo dentro.
7. En un archivo INT8 de ONNX, cada peso lleva su propio punto cero, que es el entero que representa al 0, como hace `src/edgeforge/quantize/qdq.py`. Si dos capas comparten uno, ONNX Runtime no abre el archivo en un procesador sin VNNI.

### Una transformación

Va en `src/edgeforge/transforms/`. Recibe unos pesos y devuelve otros. Copia la forma de `src/edgeforge/transforms/magnitude/`.

1. `identity` dice si lo que sale sigue siendo el mismo modelo. Si entrena, no lo es.
2. Si entrena, usa `training.loop.fit` y entra en él con un `TrainingHook`: una penalización en `loss` o una máscara en `after_step`. Así la variante y su control ven los mismos datos en el mismo orden.
3. Devuelve entonces su `Control`: de qué pesos parte y con cuántos pasos. El programa lo entrena, y lo comparte con otras técnicas que pidan el mismo.
4. `calibrates` dice si mira datos de calibración. Si es falso, no los recibe, y un mismo entrenamiento sirve para variantes que calibran de otra manera.
5. `rebuild` deja una red recién construida con la forma que tenía al guardarse, para poder cargar los pesos. Si la técnica no cambia la forma, la devuelve tal cual.
6. El parámetro `budget` del experimento ya viene aplicado en `request.budget`: no hay que leerlo.

## Escribir un experimento

Un archivo de `configs/experiments/` contesta a una pregunta. `configs/experiments/synthetic.toml` es el más corto, y su `name` es su ruta dentro de esa carpeta. Lo que no se escribe toma el valor de los contratos: `src/edgeforge/contracts/experiment.py` y `src/edgeforge/contracts/variant.py` explican cada campo.

```sh
uv run --no-sync edgeforge compare configs/experiments/synthetic.toml configs/quality/synthetic.toml
```

Sin `engines`, contesta PyTorch imitando la aritmética, que basta para saber la calidad. `limit` usa menos ejemplos, y el informe lo dice.

## C++

Cada carpeta de `native/` es un módulo con su `CMakeLists.txt`, y el de la raíz las encuentra solo. Las pruebas usan doctest, que es un solo archivo. Los avisos del compilador son errores en `make native`.

Lo que tenga que ser rápido lleva una prueba que **cuenta instrucciones** con Cachegrind en vez de medir el tiempo, porque la cuenta sale igual en una máquina ocupada. `cmake/instructions.cmake` explica cómo se declara, y falla si sube más de un 1 %.

## Dependencias

- Las versiones de los motores van fijas en `pyproject.toml`, porque lo que se dice de cada uno vale para una versión.
- `uv` deja fuera lo publicado en la última semana, para dar tiempo a que alguien descubra un paquete con código malicioso.
- Una licencia que nadie ha leído hace fallar `make licences`. Se añade a `.github/trivy.yaml` con su motivo.
- Un fallo conocido que no nos afecta se apunta en `.github/trivyignore.yaml` con el porqué y una fecha; al pasar esa fecha, la comprobación vuelve a fallar.
- Las acciones de GitHub y las imágenes van por su huella completa, con la versión en un comentario. Dependabot propone las nuevas.

## Publicar una versión

1. Un PR sube `version` en `pyproject.toml`, rehace el candado con `uv lock` y cambia `## [Unreleased]` del CHANGELOG por la versión y la fecha.
2. Ya fusionado, se pone en `main` la etiqueta `v` más esa versión.
3. `.github/workflows/release.yml` comprueba que las tres digan lo mismo, pasa las pruebas, construye el paquete y la imagen, y publica las dos cosas con sus huellas y un certificado que dice de qué commit salieron.

La primera vez, la imagen queda privada en GitHub Packages y hay que hacerla pública a mano. El mismo workflow se ensaya sin publicar nada desde la pestaña Actions, y también cuando un PR lo cambia.
