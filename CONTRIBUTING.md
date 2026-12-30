# Cómo contribuir

Antes de escribir código, abre un [issue](https://github.com/GonxKZ/edgeforge-efficient-ai-inference/issues) si el cambio es grande o cambia un contrato. Para un fallo de seguridad no abras ninguno: sigue [SECURITY.md](SECURITY.md).

## El camino corto

1. Prepara el entorno con `make setup`. Lo que hace falta está en [desarrollo](docs/desarrollo.md).
2. Escribe primero la prueba que falla y después el código que la hace pasar.
3. Pasa `make check`. Si tocas dependencias, workflows o la imagen, también `make security`.
4. Abre el PR en borrador en cuanto tengas algo que compile. El CI va probando mientras trabajas.
5. Márcalo como listo cuando pase `required`.

Para añadir un motor, una familia, una receta o una transformación, [desarrollo](docs/desarrollo.md#añadir-un-componente) dice qué archivos hacen falta y qué tiene que prometer cada uno.

## Qué se mira en un PR

- **Que haga una sola cosa**, con su prueba y su documentación.
- **Que no afirme de más.** Un número publicado lleva la orden, el commit, las semillas, la huella de los datos, las versiones y el equipo. Lo que se ha entrenado con menos datos o menos pasos se llama reducido. Un resultado malo se publica igual que uno bueno.
- **Que no cambie un margen para que algo pase.** Los de `configs/quality/` se escribieron antes de medir. Cambiar uno pide explicar por qué en la [metodología](docs/metodologia.md) e invalida lo que se juzgó con el anterior.
- **Que no salte una comprobación.** Si una regla se equivoca, se exceptúa ese caso con su motivo al lado.

## Idiomas y estilo

El código, los commits, las descripciones de los PR y el CHANGELOG van en inglés; el README y todo lo que hay en `docs/`, en español. Los mensajes siguen [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/): `fix(store): refuse a manifest that points outside its folder`.

Los comentarios cuentan un porqué, una unidad, un límite o de dónde sale una fórmula. Lo que ya dice el código no se repite.

## Licencias

Lo que envíes se publica con la licencia [MIT](LICENSE). No subas datos, pesos ni código de otros si su licencia no lo permite; de los datos, el repositorio guarda la dirección, la huella y la licencia, nunca una copia.
