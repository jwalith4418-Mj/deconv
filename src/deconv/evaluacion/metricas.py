"""Métricas por muestra para cada clase de banco. Todas reciben la estimación (tipos × muestras) y devuelven filas."""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def a_grupos(est, grupos):
    if grupos is None:
        return est
    return est.groupby(est.index.map(lambda t: grupos.get(t, t))).sum()


def m_verdad(est, banco, grupos=None, tipos_error=()):
    filas = []
    for c in est.columns:
        v = banco.verdad[c].reindex(est.index).fillna(0)
        v = v / v.sum() if v.sum() > 0 else v
        e = est[c]
        f = {'muestra': c, 'rmse': float(np.sqrt(((e - v) ** 2).mean())), 'pearson': float(np.corrcoef(e, v)[0, 1])}
        if grupos is not None:
            eg, vg = a_grupos(e.to_frame(), grupos).iloc[:, 0], a_grupos(v.to_frame(), grupos).iloc[:, 0]
            f['rmse_grupos'] = float(np.sqrt(((eg - vg.reindex(eg.index).fillna(0)) ** 2).mean()))
        for t in tipos_error:
            if t in e.index:
                f[f'error_{t}'] = float(e[t] - v[t])
        filas.append(f)
    return filas


def m_esperado(est, banco, grupos):
    g = a_grupos(est, grupos)
    filas = []
    for c in est.columns:
        esp = banco.esperado[c]
        f = {'muestra': c, 'frac_esperada': float(g.loc[g.index.intersection(esp), c].sum()),
             'primero_ok': bool(g[c].idxmax() in esp)}
        f.update({f'frac_{k}': float(x) for k, x in g[c].items()})
        filas.append(f)
    return filas


def m_pares(est, banco, grupos):
    g = a_grupos(est, grupos)
    filas = []
    for par, (a, b) in banco.pares.items():
        d = g[list(b)].mean(axis=1) - g[list(a)].mean(axis=1)
        filas.append({'muestra': par, 'suma_abs_dif': float(d.abs().sum()),
                      **{f'dif_{k}': float(x) for k, x in d.items()}})
    return filas


def lectura_madurez(est, info, ref, grupo_joven='meristema'):
    """Madurez por muestra: si el método expone pesos de metaceldas y la referencia tiene madurez, el promedio
    ponderado; si no, −(fracción del grupo joven), una madurez gruesa."""
    mc = getattr(ref, 'metaceldas', None)
    if 'pesos' in info and mc is not None and 'madurez' in mc.meta:
        from deconv.metodos.grafos import madurez_leida
        return madurez_leida(info['pesos'], mc.meta['madurez']), 'madurez_metaceldas'
    if ref.grupos is None:
        raise ValueError("para leer madurez sin metaceldas, la referencia necesita `grupos`")
    g = a_grupos(est, ref.grupos)
    if grupo_joven not in g.index:
        raise ValueError(f"para leer madurez sin metaceldas, `grupos` necesita un grupo {grupo_joven!r}")
    return -g.loc[grupo_joven], f'-frac_{grupo_joven}'


def m_orden(est, banco, info, ref):
    lect, tipo = lectura_madurez(est, info, ref)
    filas = []
    for serie, orden in banco.orden.items():
        v = lect.reindex(orden).to_numpy()
        filas.append({'muestra': serie, 'spearman': float(spearmanr(np.arange(len(orden)), v).statistic),
                      'lectura': tipo, 'lectura_por_muestra': np.round(v, 3).tolist()})
    if banco.verdad_madurez is not None:
        v = banco.verdad_madurez
        filas.append({'muestra': 'vs_verdad', 'spearman': float(spearmanr(v, lect.reindex(v.index)).statistic),
                      'lectura': tipo})
    return filas
