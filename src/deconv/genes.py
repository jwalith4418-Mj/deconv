"""Selección de genes sobre perfiles por tipo (tipos × genes, CPM)."""

import numpy as np
import pandas as pd

N_MARC, CPM_MIN = 30, 50
CPM_EXPRESADO = 10


def marcadores_por_tipo(cpm, n=N_MARC, cpm_min=CPM_MIN, excluir=frozenset()):
    """Por tipo, los n genes de mayor cociente CPM(tipo) / máx CPM(resto), con CPM ≥ cpm_min en el tipo (script 27)."""
    out = {}
    for t in cpm.index:
        otros = cpm.drop(index=t).max(axis=0)
        r = (cpm.loc[t] / otros.clip(lower=1)).where(cpm.loc[t] >= cpm_min)
        r = r.drop(index=[g for g in r.index if g in excluir], errors='ignore').dropna()
        out[t] = list(r.sort_values(ascending=False).index[:n])
    return out


def marcadores(cpm, n=N_MARC, cpm_min=CPM_MIN, excluir=frozenset()):
    return sorted({g for gs in marcadores_por_tipo(cpm, n, cpm_min, excluir).values() for g in gs})


def expresados(cpm, cpm_min=CPM_EXPRESADO):
    """Genes con CPM ≥ cpm_min en algún tipo."""
    return list(cpm.columns[(cpm >= cpm_min).any(axis=0)])


def variables(cpm, n=3000, cpm_medio=10, excluir=frozenset()):
    """Los n genes de mayor varianza de log1p(CPM) entre filas (p. ej. metaceldas), con CPM medio ≥ cpm_medio."""
    ok = (cpm.mean(axis=0) >= cpm_medio) & ~cpm.columns.isin(list(excluir))
    lv = np.log1p(cpm.loc[:, ok]).var(axis=0)
    return list(lv.sort_values(ascending=False).index[:n])


def variables_dentro(cpm, tipos, n=3000, cpm_medio=10, excluir=frozenset()):
    """Los n genes con mayor varianza de log1p(CPM) DENTRO de los tipos: la de cada gen alrededor de la media de su tipo,
    promediada sobre las filas (cada tipo pesa por cuántas filas tiene). Filas: metaceldas; `tipos`, el tipo de cada
    una. A diferencia de `variables`, no la domina la diferencia entre tipos: elige genes que cambian con la madurez."""
    ok = (cpm.mean(axis=0) >= cpm_medio) & ~cpm.columns.isin(list(excluir))
    L = np.log1p(cpm.loc[:, ok].to_numpy())
    tipos = np.asarray(tipos)
    resid = np.empty_like(L)
    for t in np.unique(tipos):
        f = tipos == t
        resid[f] = L[f] - L[f].mean(axis=0)
    v = pd.Series((resid ** 2).mean(axis=0), index=cpm.columns[ok])
    return list(v.sort_values(ascending=False).index[:n])


def resolver(seleccion, cpm, excluir=frozenset(), **kw):
    """'marcadores' | 'expresados' | 'todos' | lista de genes → lista de genes presentes en cpm."""
    if isinstance(seleccion, str):
        if seleccion == 'marcadores':
            return marcadores(cpm, excluir=excluir, **kw)
        if seleccion == 'expresados':
            return expresados(cpm, **kw)
        if seleccion == 'todos':
            return list(cpm.columns)
        raise ValueError(f"selección de genes desconocida: {seleccion!r}")
    presentes = pd.Index(cpm.columns)
    return [g for g in seleccion if g in presentes]
