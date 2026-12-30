# EdgeForge

[![CI](https://github.com/GonxKZ/edgeforge-efficient-ai-inference/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/GonxKZ/edgeforge-efficient-ai-inference/actions/workflows/ci.yml)

EdgeForge comprime modelos pequeños de IA, los ejecuta en varios motores y dice, con pruebas, qué se ha perdido por el camino. Un motor es el programa que carga un modelo ya entrenado y contesta con él, como ONNX Runtime.

Aligerar un modelo suele fallar en silencio de dos maneras, y EdgeForge vigila las dos en cada ejecución:

- **La calidad baja y nadie lo dice.** EdgeForge compara el modelo original y el comprimido ejemplo a ejemplo, calcula entre qué valores está lo que se pierde y solo acepta el comprimido si el peor de esos valores queda por debajo de un margen escrito de antemano.
- **El motor calcula en otro tipo de número y tampoco lo dice.** EdgeForge lee del propio motor qué ejecutó en cada operación y lo pone en la tabla, junto a lo que se le pidió.

## Pruébalo

Hace falta Linux en un procesador x86-64, [uv](https://docs.astral.sh/uv/) y un compilador de C++20 (`g++` o `clang++`). No hace falta tarjeta gráfica ni descargar datos: el ejemplo entrena una red diminuta con imágenes inventadas. La instalación ocupa unos 2 GB, casi todo PyTorch y los motores. En las máquinas de GitHub que comprueban cada cambio, instalarlo tarda unos 30 segundos y el ejemplo, menos de 10.

```sh
git clone https://github.com/GonxKZ/edgeforge-efficient-ai-inference.git
cd edgeforge-efficient-ai-inference
```

```bash
uv sync --frozen --extra cpu
uv run --no-sync edgeforge compare configs/experiments/synthetic.toml configs/quality/synthetic.toml
```

La orden entrena el original, lo exporta en FP32 (números de 32 bits con decimales) y en INT8 (enteros de 8 bits), abre cada archivo en un proceso propio de ONNX Runtime, compara mil respuestas y escribe esta tabla:

| Variant | Seed | Engine | What ran | SQNR (dB) | Loss | Loss against its control | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fp32 | 0 | onnxruntime (cpu, 1 thread) | native: 2 Conv[fp32], 1 Gemm[fp32] | 137.4 | - | - | reference |
| int8 | 0 | onnxruntime (cpu, 1 thread) | native: 1 QGemm[int8], 2 QLinearConv[int8] | 35.3 | +0.0000 [-0.0027, +0.0027] | - | accepted |

- **What ran** son los núcleos, es decir, las funciones del motor que hicieron las cuentas, y el tipo en que las hicieron. `native` quiere decir que coincide con lo pedido.
- **SQNR** mide en decibelios cuánto se parece la salida a la de los mismos pesos en FP32: cuanto más alto, más se parece. Cambia algo de un procesador a otro.
- **Loss** es la parte de respuestas acertadas que se pierde, con su intervalo de confianza. Aquí el margen es 0,05, y como el extremo de arriba es 0,0027, la variante se acepta.

La orden termina con un código que otro programa puede leer:

| Código | Qué significa |
|---|---|
| 0 | todas las variantes se aceptan |
| 1 | alguna pierde más que el margen |
| 2 | de alguna no hay pruebas suficientes, porque faltan ejemplos o porque no llegó a contestar |
| 3 | no se ha juzgado nada: la orden o un archivo están mal, o el programa ha fallado |

Para quedarse con un modelo comprimido y usarlo:

```bash
uv run --no-sync edgeforge export configs/experiments/synthetic.toml int8 build/int8
uv run --no-sync edgeforge infer build/int8 build/int8/reference.npz build/answers.npz
```

`export` deja en la carpeta el modelo en ONNX, sus escalas, un manifiesto con la huella de cada archivo y dieciséis ejemplos con las respuestas que debe dar. `infer` lee un `.npz`, un archivo de NumPy con una matriz para cada entrada del modelo, y escribe otro con las salidas. `edgeforge doctor` enseña qué componentes pueden usarse en la máquina, y `edgeforge <orden> --help`, las opciones de cada orden.

Sin instalar nada, con Docker:

```sh
docker build --tag edgeforge .
docker run --rm --network none edgeforge
```

## Qué funciona hoy y qué falta

El proyecto está empezando. Hoy el recorrido entero funciona con modelos y datos inventados, y sirve para comprobar el programa, no para sacar conclusiones sobre ninguna técnica. **Todavía no hay resultados con modelos de verdad.**

| | Hoy | Falta |
|---|---|---|
| Modelos | dos familias inventadas: imágenes con rayas y textos de un idioma de 64 palabras | clasificación de imágenes, predicción del consumo eléctrico y un modelo de lenguaje pequeño |
| Técnicas | INT8 con escalas fijas, y poda: poner a cero los pesos más pequeños y reentrenar | cuantización durante el entrenamiento, INT4, FP8, FP16, BF16, destilación, poda por canales y por bloques, bajo rango |
| Motores | ONNX Runtime en el procesador, y PyTorch imitando la aritmética | OpenVINO, TensorRT y PyTorch con TorchAO |
| Calidad | medidas de acierto o fallo, con la prueba de Tango | medidas continuas, como el error de una predicción, y los límites por clase o por cliente |
| Tiempo, memoria y energía | un cronómetro en C++ y la memoria de cada proceso | las campañas de medida, la latencia bajo carga y la energía |
| Informe | la tabla de un experimento | buscar la mejor variante, comparar motores y publicar con ficha |

`configs/experiments/synthetic-text.toml` ya describe la comparación de la familia de textos, pero `edgeforge compare` la rechaza antes de entrenar, porque su medida es continua.

Los márgenes de las tres familias de verdad están escritos en [`configs/quality/`](configs/quality) desde antes de entrenar ninguna red, y [la metodología](docs/metodologia.md) explica de dónde sale cada uno.

## Cómo está hecho

![Módulos de EdgeForge y el camino principal entre ellos](docs/diagramas/modulos.svg)

Cada motor, familia de modelos, técnica y formato es una carpeta que el programa descubre sola. Cada archivo se abre en su propio proceso: si un motor se cae, esa fila queda como `crashed` y las demás siguen.

- [Metodología](docs/metodologia.md): hipótesis, particiones de los datos, márgenes y pruebas estadísticas.
- [Arquitectura](docs/arquitectura.md): los módulos, por qué están separados así y qué se guarda en el disco.
- [Desarrollo](docs/desarrollo.md): preparar el entorno y añadir un motor, una familia, una receta o una transformación.
- [Decisiones](docs/adr): qué se eligió, qué se descartó y por qué.

## Límites

- Solo se instala en Linux con un procesador x86-64. No se ha probado en ARM, y el proyecto no tiene ninguno para medir.
- El tiempo de cada motor no aparece en ningún sitio: medirlo bien pide las campañas que faltan.
- El CI de GitHub no tiene tarjeta gráfica. Lo que necesite una se prueba en un equipo que la tenga, y se dice.
- Las respuestas son de un motor, un tipo de número y un equipo concretos. El mismo archivo puede contestar algo distinto en otro motor.
- Si cargas un archivo INT8 en tu propio programa y el procesador no tiene las instrucciones VNNI, pon a 1 la opción `session.x64quantprecision` de ONNX Runtime. Sin ella puede contestar mal y no avisar. EdgeForge ya lo hace.

## Qué no sale de tu equipo

Varias bibliotecas que usa EdgeForge informan a sus autores de su uso si nadie les dice lo contrario. EdgeForge lo apaga antes de cargarlas, con las variables `ORT_DISABLE_TELEMETRY`, `OPENVINO_TELEMETRY_OPTOUT`, `HF_HUB_DISABLE_TELEMETRY` y `DO_NOT_TRACK`; si ya las has puesto tú, respeta tu valor. Los registros que escribe guardan versiones, procesador y sistema, y nunca rutas del equipo ni el nombre del usuario.

## Licencia

El código se publica con licencia [MIT](LICENSE). Los datos y los modelos de terceros conservan la suya y no se incluyen en el repositorio. Para avisar de un fallo de seguridad, sigue [SECURITY.md](SECURITY.md).
