"""Métodos de deconvolución. Todos tienen `estimar(ref, bulk) -> tipos × muestras` (fracción de ARN)."""

from deconv.metodos.base import Metodo, PorMuestra
from deconv.metodos.bayesprism import BayesPrism
from deconv.metodos.clasicos import DWLS, NNLS, MuSiC
from deconv.metodos.grafos import (MetaceldasGrafo, MuestrasVecinas, ParesConfundibles, laplaciano_muestras,
                                   madurez_leida)
from deconv.metodos.plataforma import Bisque, DeMixSC, FactorGen, genes_discrepantes

__all__ = ['Metodo', 'PorMuestra', 'NNLS', 'DWLS', 'MuSiC', 'Bisque', 'DeMixSC', 'FactorGen', 'genes_discrepantes',
           'MetaceldasGrafo', 'ParesConfundibles', 'MuestrasVecinas', 'laplaciano_muestras', 'madurez_leida',
           'BayesPrism', 'catalogo']


def catalogo(con_bayesprism=False, **kw_bayesprism):
    """Los métodos con la configuración de la tesis, listos para `comparar`. Bisque y BayesPrism necesitan
    ref.celulas; los de grafos de metaceldas, ref.metaceldas; DeMixSC sin genes discrepantes es su versión sin ajuste."""
    m = {
        'nnls_marc': NNLS(),
        'nnls_todos': NNLS(genes='expresados'),
        'dwls': DWLS(),
        'music': MuSiC(),
        'bisque': Bisque(),
        'demixsc_sin_ajuste': DeMixSC(),
        'factor_gen': FactorGen(),
        'metaceldas_l0': MetaceldasGrafo(lam=0),
        'metaceldas_l1': MetaceldasGrafo(lam=1),
        'pares_confundibles': ParesConfundibles(),
    }
    if con_bayesprism:
        m['bayesprism'] = BayesPrism(**kw_bayesprism)
    return m
