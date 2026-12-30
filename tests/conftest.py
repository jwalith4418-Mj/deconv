"""Atlas sintético chico: 5 tipos con marcadores claros, un eje de madurez dentro de cada tipo, 3 muestras."""

import numpy as np
import pandas as pd
import pytest

from deconv import Metaceldas, Referencia

TIPOS = ['A', 'B', 'C', 'D', 'E']
N_GENES, CEL_TIPO = 400, 400


def _atlas(seed=0):
    rng = np.random.default_rng(seed)
    genes = [f"G{i:04d}" for i in range(N_GENES)]
    base = rng.gamma(1.0, 1.0, N_GENES)
    # perfiles por tipo: 40 marcadores propios × 8; genes de madurez que suben (100–140) o bajan (140–180) con el eje
    X, tipo, muestra, mad, lat = [], [], [], [], []
    for k, t in enumerate(TIPOS):
        perfil = base.copy()
        perfil[200 + 40 * k: 240 + 40 * k] *= 8
        m = rng.uniform(0, 1, CEL_TIPO)
        for i in range(CEL_TIPO):
            p = perfil.copy()
            p[100:140] *= 1 + 4 * m[i]
            p[140:180] *= 1 + 4 * (1 - m[i])
            X.append(rng.poisson(p / p.sum() * 2000))
        tipo += [t] * CEL_TIPO
        muestra += list(rng.choice(['m1', 'm2', 'm3'], CEL_TIPO))
        mad += list(m)
        lat.append(np.column_stack([np.full(CEL_TIPO, 10.0 * k), 3 * m, rng.normal(0, 0.1, CEL_TIPO)]))
    return np.array(X), genes, np.array(tipo), np.array(muestra), np.array(mad), np.vstack(lat)


@pytest.fixture(scope='session')
def atlas():
    return _atlas()


@pytest.fixture(scope='session')
def ref(atlas):
    X, genes, tipo, muestra, mad, lat = atlas
    r = Referencia.desde_conteos(X, genes, tipo, muestra, guardar_celulas=True, min_celulas=100,
                                 grupos={'A': 'g1', 'B': 'g1', 'C': 'g2', 'D': 'g2', 'E': 'meristema'})
    mc = Metaceldas.construir(X, genes, tipo, lat, cel_por_meta=40, min_celulas=100)
    # madurez de cada metacelda = media de la madurez real de sus células (vía el latente: z1 = 3 · madurez)
    mc.meta['madurez'] = (mc.meta['z1'] / 3).groupby(mc.meta['tipo']).rank(pct=True)
    return r.con(metaceldas=mc)


@pytest.fixture(scope='session')
def mezcla(ref):
    """Bulk = mezcla exacta de perfiles con fracciones de ARN conocidas (tipos × 4 muestras)."""
    F = pd.DataFrame({'s1': [.4, .3, .1, .1, .1], 's2': [.1, .1, .5, .2, .1], 's3': [.2, .2, .2, .2, .2],
                      's4': [.05, .6, .05, .25, .05]}, index=TIPOS)
    B = ref.cpm.T @ F
    return B, F
