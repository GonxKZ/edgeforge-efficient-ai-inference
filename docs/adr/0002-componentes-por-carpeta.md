# 0002. Los componentes se descubren por su carpeta

Fecha: 28-12-2026. Estado: aceptada.

## El problema

El proyecto crece en cuatro direcciones a la vez: motores, familias de modelos, transformaciones y recetas. Con una lista central, cada pieza nueva cambia el mismo archivo que las demás. Y para saber qué hay, no se puede importar todo: cargar PyTorch tarda, y TensorRT ni siquiera está en la mayoría de los equipos.

## La decisión

Un componente es una carpeta dentro de `engines`, `families`, `transforms` o `recipes`, con un `plugin.py` que define `PLUGIN`: quién es, qué módulos necesita, qué función lo crea, un ejemplo de uso y su revisión. `src/edgeforge/registry.py` recorre las carpetas, lee esas fichas y carga el componente solo cuando alguien lo pide. El nombre es el de la carpeta; si la ficha dice otro, es un error.

Las pruebas de contrato recorren el mismo registro y usan el ejemplo de cada ficha, de modo que un componente nuevo se prueba sin escribir una línea en un archivo común. Las órdenes de la línea de comandos y las operaciones del proceso de trabajo se encuentran igual, por el nombre de su archivo.

## Qué se consigue y qué cuesta

- Dos personas pueden añadir dos motores a la vez sin tocarse.
- `edgeforge doctor` enseña todos los componentes, también los que no se pueden usar en ese equipo, y dice qué les falta.
- Un componente no puede vivir fuera del paquete. Hoy no hace falta; si alguien lo pide, los puntos de entrada de Python se pueden añadir al registro sin cambiar los componentes.
- El tipo de cada componente se comprueba al ejecutar las pruebas de contrato, no al importarlo.

## Lo que se descartó

- **Una lista o un `enum` central.** Todos los cambios chocan en él.
- **Decoradores que registran al importar.** Obligan a importar todo para saber qué hay.
- **Puntos de entrada de Python.** Sirven para piezas que publica otro, y obligan a reinstalar para que aparezca una nueva.
