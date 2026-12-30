"""Datos de juguete para probar el paquete y para los notebooks de ejemplo: un atlas unicelular inventado con los tipos
de la raíz. No hay biología acá: cada tipo tiene genes marcadores propios y un eje de "madurez" que sube y baja
algunos genes dentro del tipo.

    from deconv import sintetico
    ref = sintetico.referencia()                    # Referencia lista para usar (con células)
    bulk, verdad = sintetico.mezclas(ref, n=6)      # bulk genes × muestras y las fracciones verdaderas
"""

import numpy as np
import pandas as pd

from deconv.referencia import Referencia

TIPOS_RAIZ = ['Lateral Root Cap', 'Trichoblast', 'Atrichoblast', 'Cortex', 'Endodermis', 'Xylem Pole Pericycle',
              'Phloem pole pericycle', 'Procambium', 'Metaxylem', 'Protoxylem', 'Protophloem', 'Phloem']

GRUPOS_RAIZ = {'Lateral Root Cap': 'cofia', 'Trichoblast': 'epidermis', 'Atrichoblast': 'epidermis',
               'Cortex': 'corteza', 'Endodermis': 'endodermis'} | {
    t: 'estela' for t in ['Xylem Pole Pericycle', 'Phloem pole pericycle', 'Procambium', 'Metaxylem', 'Protoxylem',
                          'Protophloem', 'Phloem']}


def referencia(tipos=TIPOS_RAIZ, n_genes=600, cel_por_tipo=300, muestras=('m1', 'm2', 'm3'), marcadores=30, seed=0,
               guardar_celulas=True):
    """Atlas sintético: `cel_por_tipo` células por tipo repartidas en `muestras`, con conteos Poisson.

    Cada tipo tiene `marcadores` genes propios ocho veces más expresados que el fondo. Los tipos son nombres de la raíz
    para que los resultados se puedan dibujar con `graficos.corte_raiz`.
    """
    rng = np.random.default_rng(seed)
    genes = [f"G{i:04d}" for i in range(n_genes)]
    base = rng.gamma(1.0, 1.0, n_genes)
    X, tipo, muestra = [], [], []
    for k, t in enumerate(tipos):
        perfil = base.copy()
        perfil[marcadores * k: marcadores * (k + 1)] *= 8
        for _ in range(cel_por_tipo):
            X.append(rng.poisson(perfil / perfil.sum() * 2000))
        tipo += [t] * cel_por_tipo
        muestra += list(rng.choice(list(muestras), cel_por_tipo))
    grupos = {t: GRUPOS_RAIZ.get(t, t) for t in tipos}
    return Referencia.desde_conteos(np.array(X), genes, tipo, muestra, guardar_celulas=guardar_celulas,
                                    min_celulas=50, grupos=grupos)


def mezclas(ref, n=6, concentracion=2.0, ruido=0.0, seed=0):
    """Bulk inventado: mezcla de los perfiles de `ref` con fracciones de ARN conocidas.

    Devuelve (bulk genes × muestras, verdad tipos × muestras). `concentracion` baja → mezclas más dominadas por pocos
    tipos; `ruido` es el sigma de un ruido lognormal por gen.
    """
    rng = np.random.default_rng(seed)
    P = ref.cpm.T
    F = rng.dirichlet(np.full(len(ref.tipos), concentracion), size=n).T
    B = P.to_numpy() @ F
    if ruido:
        B = B * rng.lognormal(0, ruido, B.shape)
    cols = [f"muestra_{i + 1}" for i in range(n)]
    return (pd.DataFrame(B, index=P.index, columns=cols), pd.DataFrame(F, index=ref.tipos, columns=cols))
