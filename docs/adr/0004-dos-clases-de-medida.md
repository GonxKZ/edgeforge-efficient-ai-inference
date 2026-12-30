# 0004. Dos clases de medida que no se mezclan

Fecha: 28-12-2026. Estado: aceptada. Están hechos los tipos y el cronómetro; las campañas que los usan, todavía no.

## El problema

«¿Es más rápida esta variante?» y «¿cuántos milisegundos tarda?» parecen la misma pregunta y no lo son. En un portátil compartido, el tiempo de pared depende de lo que haga el resto de la máquina, de la temperatura y de la frecuencia del procesador. Una cifra tomada así se puede publicar sin querer, y nadie que la lea sabrá que otro día habría salido otra.

## La decisión

Cada conjunto de medidas lleva escrita su clase, `comparison` o `publication`, y no se puede separar de ella: `SampleSet` guarda las dos cosas juntas.

| | Comparación | Publicación |
|---|---|---|
| Qué contesta | si una variante es más rápida que otra | cuánto tarda |
| Reloj | tiempo de procesador de un hilo | tiempo de pared |
| Máquina | puede estar ocupada: las variantes se alternan y se repite una copia de la referencia | en una ventana tranquila, comprobada antes y después |
| Qué se puede decir | cocientes, con su intervalo | percentiles, peticiones por segundo y energía |

El cronómetro anota para cada petición cuándo tenía que salir, cuándo salió, cuándo empezó y cuándo terminó, el tiempo de procesador, si el sistema interrumpió el hilo y cuánto tardó después un bucle de trabajo conocido, que descubre los cambios de frecuencia. Está en C++, para que medir cueste lo mínimo, y una prueba cuenta sus instrucciones.

La latencia se cuenta desde la hora a la que la petición debía salir. Si se contara desde que sale, un cliente que espera antes de volver a pedir escondería las colas que sufre una persona.

## Qué se consigue y qué cuesta

- Se puede trabajar en una máquina compartida y sacar conclusiones, siempre como cocientes.
- Los tiempos absolutos esperan a que la máquina esté tranquila. Si no lo está, la tabla dice «sin medir».
- El tiempo de procesador no ve lo que ocurre fuera de él, así que no sirve para la gráfica: ahí las comparaciones necesitan su propio reloj, con las variantes también alternadas.

## Lo que se descartó

- **Una sola clase con un aviso.** Los avisos se pierden al copiar una cifra.
- **Medir en GitHub.** Sus máquinas son virtuales y compartidas, y cambian de procesador de una ejecución a otra.
- **Repetir muchas veces y quedarse con el mínimo.** Oculta justo las esperas que nota quien usa el modelo.
