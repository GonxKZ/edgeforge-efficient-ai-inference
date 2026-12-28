# Seguridad

## Avisar de un fallo

Usa el [aviso privado de GitHub](https://github.com/GonxKZ/edgeforge-efficient-ai-inference/security/advisories/new). Llega solo a quien mantiene el proyecto. No abras un issue ni un PR hasta que haya un arreglo publicado.

Cuenta qué versión o commit usas, qué hiciste y qué pasó. Si hace falta un archivo para repetirlo, adjúntalo en el aviso. No hay un plazo garantizado de respuesta: es un proyecto de una persona.

Se corrige la última versión publicada y la rama `main`.

## Qué cuenta como un fallo

EdgeForge abre modelos, datos y archivos de configuración que pueden venir de cualquiera. Es un fallo que uno de ellos consiga:

- ejecutar código al leerse;
- leer o escribir fuera de las carpetas de datos, almacén y resultados;
- pasar por otro archivo sin que cambie su huella;
- hacer que se dé por buena una variante que pierde más de lo permitido, o abrir la partición de prueba sin que quede escrito;
- sacar del equipo rutas, nombres o cualquier dato de quien lo usa.

También lo es que la imagen o una versión publicada traigan una dependencia con un fallo conocido que nos afecte.

## Qué no

- **Los motores son programas de otros.** Un archivo mal hecho puede cerrar ONNX Runtime. EdgeForge lo abre en un proceso aparte, y ese proceso muere solo, pero **no lo encierra**: tiene los permisos de quien da la orden. Para un modelo que no es de fiar, usa la imagen sin red, `docker run --rm --network none`.
- **Quien puede escribir en tu almacén puede cambiar tus modelos.** La huella descubre un cambio accidental o a medias, no a quien rehace la carpeta entera con otra huella y edita las notas.

Lo que se comprueba en cada cambio está en [desarrollo](docs/desarrollo.md#las-comprobaciones), y de qué no se fía el programa, en la [arquitectura](docs/arquitectura.md#de-qué-no-se-fía).
