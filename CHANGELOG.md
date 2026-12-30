# Changelog

## Sin publicar

Primera versión pública del paquete (código de la versión 0.1.0 de la tesis).

- `Referencia` desde AnnData, matriz de conteos o tabla (muestra, tipo); células y metaceldas opcionales.
- Diez métodos con la misma interfaz `estimar(ref, bulk)`: NNLS, DWLS, MuSiC, Bisque, DeMixSC, FactorGen,
  MetaceldasGrafo, ParesConfundibles, MuestrasVecinas y BayesPrism (por R).
- Evaluación: bancos de cuatro clases (`verdad`, `esperado`, `pares`, `orden`), mezclas simuladas y `comparar`.
- Gráficos: corte transversal esquemático de la raíz de *Arabidopsis*.
- Atlas sintético (`deconv.sintetico`) y tres notebooks de ejemplo.
- Imagen Apptainer con R y BayesPrism (`contenedor/`).
- Licencia MIT.
