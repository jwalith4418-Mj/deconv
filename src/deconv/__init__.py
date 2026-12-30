"""deconv: deconvolución de bulk con una referencia unicelular.

    from deconv import Referencia, metodos, evaluacion
    ref = Referencia.desde_anndata(adata, tipo='celltype_fine', muestra='sample', guardar_celulas=True)
    est = metodos.NNLS().estimar(ref, bulk)          # tipos × muestras, fracción de ARN
    res = evaluacion.comparar(metodos.catalogo(), bancos, ref)
    res.resumen()
"""

from deconv import evaluacion, metodos, sintetico
from deconv.referencia import Celulas, Metaceldas, Referencia

__version__ = '0.1.0'
# `deconv.graficos` no se importa acá porque necesita matplotlib (opcional): `from deconv import graficos`
__all__ = ['Referencia', 'Celulas', 'Metaceldas', 'metodos', 'evaluacion', 'sintetico']
