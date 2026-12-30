# 0003. Lo construido se guarda por su huella

Fecha: 28-12-2026. Estado: aceptada.

## El problema

Entrenar una red y escribir sus variantes lleva horas, así que una tanda cortada tiene que poder seguir. Pero reutilizar un archivo viejo después de cambiar el código que lo escribe da un resultado falso que nadie nota. Además, el archivo puede haber cambiado en el disco o venir de otra persona.

## La decisión

Pesos y archivos de motor viven en carpetas que se llaman como su SHA-256. La huella cubre cada archivo y lo que el manifiesto dice del modelo: qué capas se cuantizaron, cuáles no y por qué, y si se volvió a entrenar. Quedan fuera el nombre de la variante, la carpeta y la fecha, de manera que dos experimentos que llegan al mismo archivo lo comparten. Abrir una carpeta comprueba cada byte.

Aparte, una nota en `keys/` une **cómo se construyó** con lo que salió. Su nombre es la huella de la petición entera: la familia, la semilla, los pesos de partida, la precisión, la calibración, los parámetros y la **revisión** del componente y de la familia. Las recetas que parten del archivo en FP32 llevan también la huella de ese archivo. Así, quien cambia una receta sube su revisión, y todo lo que salió de ella se construye otra vez, sin tener que saber qué otras recetas la usan.

## Qué se consigue y qué cuesta

- Repetir un experimento construye solo lo que falta.
- Un byte cambiado se descubre al abrir, con un mensaje que dice qué carpeta borrar.
- Dos procesos pueden guardar lo mismo a la vez: cada uno escribe en una carpeta propia y le cambia el nombre al terminar. Si el disco se llena a mitad, no queda nada a medias.
- Abrir un archivo cuesta leerlo entero.
- Olvidarse de subir la revisión devuelve lo antiguo. La prueba de contrato mira que la misma petición dé el mismo archivo, pero no puede saber que debería dar otro.
- El almacén crece hasta que alguien borra carpetas. Borrar una es seguro: se vuelve a construir si hace falta.

## Lo que se descartó

- **Nombres con fecha o con el experimento.** No dicen si dos archivos son iguales ni si uno ha cambiado.
- **Mirar la fecha de modificación.** No sabe nada de los parámetros, y una copia la cambia.
- **MLflow, DVC o una base de datos.** Son otro servicio u otro formato que mantener para algo que resuelven unas carpetas; aquí nadie más escribe a la vez.
- **Git LFS.** Los pesos no van al repositorio.
