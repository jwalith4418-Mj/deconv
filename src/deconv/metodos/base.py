"""Interfaz común: un método recibe una Referencia y un bulk (genes × muestras) y devuelve la fracción de ARN de cada
tipo (tipos × muestras, columnas que suman 1)."""

import numpy as np
import pandas as pd


def como_tabla(bulk):
    if isinstance(bulk, pd.Series):
        bulk = bulk.to_frame(bulk.name or 'muestra')
    bulk = bulk[~bulk.index.duplicated()]
    return bulk.astype(float)


class Metodo:
    """Base. Las subclases definen `_estimar(ref, B, genes)`, donde ref ya está restringida a los genes comunes con el
    bulk, B es el bulk en CPM sobre esos genes y `genes` es la selección del método. Después de `estimar`, `info_`
    guarda lo que el método quiera exponer (pesos, factores, aristas…)."""

    nombre = 'metodo'
    genes = 'marcadores'

    def __init__(self, genes=None):
        if genes is not None:
            self.genes = genes
        self.info_ = {}

    def estimar(self, ref, bulk):
        ref_r, B = self.preparar(ref, bulk)
        self.info_ = {}
        genes = self._seleccionar(ref_r)
        if not genes:
            raise ValueError(f"{self.nombre}: no quedan genes en común con el bulk")
        self.info_['n_genes'] = len(genes)
        est = self._estimar(ref_r, B, genes)
        return est.reindex(ref_r.tipos).fillna(0.0)

    __call__ = estimar

    def _seleccionar(self, ref):
        """Genes del método sobre la referencia ya restringida al bulk. Las subclases pueden sumar criterios."""
        return ref.seleccionar(self.genes)

    @staticmethod
    def preparar(ref, bulk):
        bulk = como_tabla(bulk)
        ref_r = ref.restringir(ref.genes.intersection(bulk.index))
        B = bulk.loc[ref_r.genes]
        return ref_r, B / B.sum() * 1e6

    def _estimar(self, ref, B, genes):
        raise NotImplementedError

    def __repr__(self):
        p = {k: v for k, v in vars(self).items() if not k.startswith('_') and k != 'info_'}
        return f"{type(self).__name__}({', '.join(f'{k}={v!r}' for k, v in p.items())})"


class PorMuestra(Metodo):
    """Métodos que resuelven cada muestra por separado: definen `_una(ref, b, genes) -> array por tipo`."""

    def _estimar(self, ref, B, genes):
        return pd.DataFrame({c: self._una(ref, B.loc[genes, c], genes) for c in B.columns}, index=ref.tipos)

    def _una(self, ref, b, genes):
        raise NotImplementedError


def frac_arn_desde_celulas(p, tam):
    a = np.asarray(p) * np.asarray(tam)
    return a / a.sum()
