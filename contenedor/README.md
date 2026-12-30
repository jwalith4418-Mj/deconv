# Imagen Apptainer de deconv

Imagen autocontenida (Python 3.13 + deconv con los extras `atlas` y `graficos` + pytest + JupyterLab +
R 4.5 con BayesPrism 2.2.3 fijado al commit 1905205, ~350 MB). Con los 10 métodos disponibles; `BayesPrism()` usa el
`Rscript` de la imagen sin configurar nada (`comando` y `rlib` quedan por defecto).

## Construir

Desde la raíz del repo (necesita red para bajar `python:3.13-slim` de Docker Hub):

```bash
# si el caché por defecto de apptainer no es tuyo (cluster compartido), usá uno propio:
export APPTAINER_CACHEDIR=$HOME/.apptainer_cache APPTAINER_TMPDIR=$HOME/.apptainer_tmp
mkdir -p $APPTAINER_CACHEDIR $APPTAINER_TMPDIR
apptainer build --fakeroot deconv.sif contenedor/deconv.def
```

El build tarda ~4 min, corre los tests (22) y comprueba que `library(BayesPrism)` carga (`%test`). Sin `--fakeroot`, usar `sudo apptainer build ...`.

## Usar

```bash
apptainer run deconv.sif mi_script.py                       # python mi_script.py dentro de la imagen
apptainer exec deconv.sif python -c "import deconv; print(deconv.__version__)"
apptainer exec deconv.sif jupyter lab --no-browser --ip=127.0.0.1 /opt/deconv/examples/notebooks
apptainer run --bind /ruta/a/datos:/datos deconv.sif mi_script.py          # datos fuera de $HOME
```

Apptainer monta `$HOME` y el directorio actual solos, así que los scripts y tablas propios se ven sin `--bind`.
La imagen es de solo lectura: las salidas se escriben en el directorio actual o en uno montado.
Copia del paquete, README y ejemplos en `/opt/deconv`.

## Tamaño

La definición saca compiladores y cabeceras (boost, libstdc++-dev, etc.) que arrastran los paquetes de R de
Bioconductor y no hacen falta para correr. Eso, más borrar docs y cachés, bajó la imagen de 494 a ~350 MB.
`--mksquashfs-args "-comp zstd -Xcompression-level 19"` en el build comprime mejor, pero quien la use necesita un
Apptainer/kernel con soporte de squashfs+zstd; sin esa opción es gzip, que corre en cualquier lado.
