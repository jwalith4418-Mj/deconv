"""Evaluación: bancos de prueba, métricas, mezclas simuladas y comparación de métodos."""

from deconv.evaluacion.bancos import Banco
from deconv.evaluacion.comparar import Resultados, comparar
from deconv.evaluacion.simulacion import mezclas_celulas, mezclas_perfiles, secciones_madurez

__all__ = ['Banco', 'comparar', 'Resultados', 'mezclas_perfiles', 'mezclas_celulas', 'secciones_madurez']
