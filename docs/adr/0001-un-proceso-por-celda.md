# 0001. Un proceso por celda

Fecha: 28-12-2026. Estado: aceptada.

## El problema

Un motor de inferencia es una biblioteca nativa que no controlamos. Puede cerrar el programa entero al abrir un archivo, dejar hilos en marcha, cambiar ajustes que afectan a la siguiente biblioteca o quedarse con memoria después de cerrarse. Si todos corren en el proceso que dirige el experimento, un fallo pierde las horas de los demás, y la memoria que se mide es la suma de todos.

## La decisión

Cada celda, que es un archivo en un motor, en un dispositivo y con un tamaño de lote, se abre en su propio proceso, `python -m edgeforge.worker`. El programa y él se hablan con una línea de JSON por la entrada y otra por la salida. Cada operación (comprobar la fidelidad, contestar a los ejemplos, contar qué corrió) es un archivo de `src/edgeforge/worker/operations/`.

Las tablas de respuestas no pasan por esa tubería: el proceso las escribe en un `.npz` y contesta con su ruta.

Para saber qué ejecutó el motor hay que abrirlo con la traza encendida, y la traza cambia los tiempos. Por eso la celda se abre dos veces: una con traza, para mirar, y otra sin ella, para contestar.

## Qué se consigue y qué cuesta

- Un motor que muere deja una fila `crashed` con el código de salida y la operación en que ocurrió. Las demás filas siguen.
- El proceso no carga PyTorch si el motor no lo usa, y su memoria es solo la suya.
- Lo que la biblioteca escriba por pantalla va aparte y no rompe las respuestas.
- Cada proceso tiene su carpeta temporal, que se borra aunque muera: ahí quedaba el perfil del motor, que puede ocupar muchos megabytes.
- Arrancar un proceso cuesta el tiempo de importar la biblioteca, y se paga en cada celda. Cuando arrancar sea muy caro, como con CUDA, se dejará el proceso abierto y se le pedirán varias cosas.

## Lo que se descartó

- **Todo en un proceso.** Es más corto de escribir, y el primer motor que se cae lo para todo.
- **`multiprocessing`.** Con `fork`, el hijo hereda los hilos y la memoria del padre, que es lo que se quiere evitar. Con `spawn`, los objetos viajan con `pickle`, que ejecuta código al leerse y que este repositorio prohíbe.
- **Un servidor HTTP por motor.** Añade puertos, dependencias y una superficie que proteger, y quien pregunta es siempre un solo programa en el mismo equipo.
