"""Deconvolución con grafos: entre metaceldas de la referencia (scripts 32/34/36), entre tipos confundibles (35) y entre
muestras bulk vecinas (33, prueba 4; la idea de CARD)."""

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.optimize import nnls

from deconv import genes as _genes
from deconv import solvers
from deconv.metodos.base import Metodo


def _pesos_a_tipos(W, meta, tipos):
    W = np.clip(W, 0, None)
    f = pd.DataFrame(W, index=meta.index).groupby(meta['tipo'].to_numpy()).sum()
    return (f / f.sum()).reindex(tipos).fillna(0)


def _sistema_metaceldas(ref, B, genes, k):
    """X (genes × metaceldas) y b con cada gen dividido por su media entre metaceldas, laplaciano y escala de λ."""
    mc = ref.metaceldas
    if mc is None:
        raise ValueError("este método necesita ref.metaceldas")
    genes = [g for g in genes if g in mc.cpm.columns]
    escala = mc.cpm[genes].mean(axis=0).replace(0, 1)
    X = (mc.cpm[genes] / escala).T.to_numpy()
    L, nnz = mc.laplaciano(k)
    Bs = B.loc[genes].div(escala, axis=0).to_numpy()
    return X, Bs, L, np.linalg.norm(X) ** 2 / nnz, genes


class MetaceldasGrafo(Metodo):
    """Un peso w_c ≥ 0 por metacelda, suavizado sobre el grafo kNN de metaceldas:
        min ‖b − X w‖² + λ wᵀ L w,  w ≥ 0     (wᵀLw = Σ_(i~j) (w_i − w_j)²)
    Fracción de un tipo = suma de los pesos de sus metaceldas. lam es relativo a ‖X‖²/‖B‖² (con λ = 0 es NNLS sobre
    metaceldas). Necesita ref.metaceldas. info_['pesos'] (metaceldas × muestras) sirve para leer la madurez con
    `madurez_leida`.

    genes='variables' usa los `n_variables` genes que más varían dentro de cada tipo entre sus metaceldas
    (`genes.variables_dentro`) en vez de los marcadores de tipo. Es lo recomendado para LEER MADUREZ: en Brady sube el
    Spearman de 0.815 a 0.941 y en el control simulado baja el error (experimentos 20 a 22). No para estimar tipos: en
    GSE7636 la diferencia entre raíz entera y protoplastos sube de 0.16 a 0.59. Por eso no es el default."""

    nombre = 'metaceldas_grafo'

    def __init__(self, lam=1.0, genes=None, k=10, tol=1e-7, max_iter=20000, n_variables=3000):
        super().__init__(genes)
        self.lam, self.k, self.tol, self.max_iter, self.n_variables = lam, k, tol, max_iter, n_variables

    def _seleccionar(self, ref):
        if isinstance(self.genes, str) and self.genes == 'variables':
            mc = ref.metaceldas
            if mc is None:
                raise ValueError("genes='variables' necesita ref.metaceldas")
            comunes = [g for g in ref.genes if g in mc.cpm.columns]
            return _genes.variables_dentro(mc.cpm[comunes], mc.meta['tipo'], n=self.n_variables, excluir=ref.excluir)
        return super()._seleccionar(ref)

    def _estimar(self, ref, B, genes):
        X, Bs, L, esc, _ = _sistema_metaceldas(ref, B, genes, self.k)
        W = np.column_stack([solvers.nnls_laplaciano(X, Bs[:, j], L, self.lam * esc, self.tol, self.max_iter)
                             for j in range(Bs.shape[1])])
        meta = ref.metaceldas.meta
        self.info_['pesos'] = pd.DataFrame(W, index=meta.index, columns=B.columns)
        return _pesos_a_tipos(W, meta, ref.tipos).set_axis(B.columns, axis=1)


def madurez_leida(pesos, madurez):
    """Madurez de cada muestra = promedio de la madurez de las metaceldas ponderado por sus pesos."""
    W = pesos.clip(lower=0)
    m = madurez.reindex(W.index)
    return (W.mul(m, axis=0).sum() / W.sum()).rename('madurez')


class ParesConfundibles(Metodo):
    """NNLS por tipos con una penalización que achica el reparto DENTRO de pares de tipos confundibles (script 35):
        min ‖S̃x − b̃‖² + γ Σ_(i~j) (p_j x_i − p_i x_j)²,  x ≥ 0
    p = composición de ARN de la referencia: el término es 0 si el par se reparte como en la referencia, así que deja
    libre la SUMA del par. Las aristas son pares cuyas estimaciones correlacionan < tau entre remuestreos de genes
    (bootstrap sobre las muestras `aristas_desde`, por defecto todas), o se pasan en `aristas`.
    gamma es relativo a ‖S̃‖²/‖D‖². Riesgo: si la composición real se aparta de la referencia (un mutante sin
    endodermis), la penalización empuja hacia la referencia."""

    nombre = 'pares_confundibles'

    def __init__(self, gamma=1.0, tau=-0.3, n_boot=200, aristas=None, aristas_desde=None, genes=None, seed=0):
        super().__init__(genes)
        self.gamma, self.tau, self.n_boot = gamma, tau, n_boot
        self.aristas, self.aristas_desde, self.seed = aristas, aristas_desde, seed

    def correlacion_bootstrap(self, A, Y):
        """Correlación media (entre muestras) de las estimaciones por tipo en remuestreos de genes."""
        rng = np.random.default_rng(self.seed)
        n = A.shape[0]
        cs = []
        for j in range(Y.shape[1]):
            E = np.vstack([solvers.normalizar(nnls(A[i], Y[i, j], maxiter=50 * A.shape[1])[0])
                           for i in (rng.integers(0, n, n) for _ in range(self.n_boot))])
            with np.errstate(invalid='ignore', divide='ignore'):
                cs.append(np.corrcoef(E, rowvar=False))
        return np.nanmean(cs, axis=0)

    def _estimar(self, ref, B, genes):
        tipos = list(ref.tipos)
        A, Y, _ = solvers.escalar(ref.cpm[genes].T.to_numpy(), B.loc[genes].to_numpy())
        if self.aristas is None:
            cols = list(B.columns) if self.aristas_desde is None else list(self.aristas_desde)
            C = pd.DataFrame(self.correlacion_bootstrap(A, Y[:, [B.columns.get_loc(c) for c in cols]]),
                             index=tipos, columns=tipos)
            aristas = [(a, b) for a, b in combinations(tipos, 2) if C.loc[a, b] < self.tau]
            self.info_['correlacion'] = C
        else:
            aristas = [(a, b) for a, b in self.aristas if a in tipos and b in tipos]
        self.info_['aristas'] = aristas
        p = ref.composicion
        idx = {t: i for i, t in enumerate(tipos)}
        D = np.zeros((len(aristas), len(tipos)))
        for r, (a, b) in enumerate(aristas):
            D[r, idx[a]], D[r, idx[b]] = p[b], -p[a]
        esc = np.linalg.norm(A) ** 2 / max(np.linalg.norm(D) ** 2, 1e-12)
        Aa = np.vstack([A, np.sqrt(self.gamma * esc) * D]) if aristas else A
        out = {}
        for j, c in enumerate(B.columns):
            ya = np.concatenate([Y[:, j], np.zeros(len(aristas))]) if aristas else Y[:, j]
            out[c] = solvers.normalizar(nnls(Aa, ya, maxiter=50 * Aa.shape[1])[0])
        return pd.DataFrame(out, index=tipos)


def laplaciano_muestras(columnas, vecinos='cadena'):
    """Laplaciano del grafo entre muestras. vecinos: 'cadena' (en el orden de las columnas), una lista de pares
    (muestra_a, muestra_b), o un dict {serie: [muestras en orden]} (una cadena por serie)."""
    columnas = list(columnas)
    pos = {c: i for i, c in enumerate(columnas)}
    if isinstance(vecinos, str):
        if vecinos != 'cadena':
            raise ValueError(f"vecinos desconocido: {vecinos!r}")
        pares = list(zip(columnas[:-1], columnas[1:]))
    elif isinstance(vecinos, dict):
        pares = [p for orden in vecinos.values() for p in zip(orden[:-1], orden[1:])]
    else:
        pares = list(vecinos)
    L = np.zeros((len(columnas), len(columnas)))
    for a, b in pares:
        i, j = pos[a], pos[b]
        L[i, i] += 1
        L[j, j] += 1
        L[i, j] -= 1
        L[j, i] -= 1
    return L


class MuestrasVecinas(Metodo):
    """Todas las muestras juntas, pidiendo que muestras vecinas (secciones consecutivas, tiempos, spots) tengan pesos
    parecidos; es la idea de CARD (Ma y Zhou 2022) con un laplaciano en vez de un modelo CAR:
        min Σ_k ‖b_k − X w_k‖² + λ Σ_k w_kᵀ L w_k + μ Σ_(k~l) ‖w_k − w_l‖²,  W ≥ 0
    nivel='tipos': X = perfiles por tipo (L = 0). nivel='metaceldas': X = metaceldas con el laplaciano del kNN.
    mu es relativo a ‖X‖²/K (K = número de muestras); lam, a ‖X‖²/‖B‖². Con mu = 0 es resolver cada muestra sola."""

    nombre = 'muestras_vecinas'

    def __init__(self, mu=1.0, lam=0.0, nivel='tipos', vecinos='cadena', genes=None, k=10, tol=1e-7,
                 max_iter=20000):
        super().__init__(genes)
        if nivel not in ('tipos', 'metaceldas'):
            raise ValueError("nivel: 'tipos' o 'metaceldas'")
        self.mu, self.lam, self.nivel, self.vecinos = mu, lam, nivel, vecinos
        self.k, self.tol, self.max_iter = k, tol, max_iter

    def _estimar(self, ref, B, genes):
        if self.nivel == 'tipos':
            X, Bs, _ = solvers.escalar(ref.cpm[genes].T.to_numpy(), B.loc[genes].to_numpy())
            L, lam = np.zeros((X.shape[1], X.shape[1])), 0.0
        else:
            X, Bs, L, esc, _ = _sistema_metaceldas(ref, B, genes, self.k)
            lam = self.lam * esc
        Lm = laplaciano_muestras(B.columns, self.vecinos)
        mu = self.mu * np.linalg.norm(X) ** 2 / B.shape[1]
        W, it = solvers.nnls_conjunto(X, Bs, L, lam, Lm, mu, self.tol, self.max_iter)
        self.info_['iteraciones'] = it
        self.info_['convergio'] = it < self.max_iter
        if self.nivel == 'tipos':
            W = np.clip(W, 0, None)
            return pd.DataFrame(W / W.sum(axis=0), index=ref.tipos, columns=B.columns)
        meta = ref.metaceldas.meta
        self.info_['pesos'] = pd.DataFrame(W, index=meta.index, columns=B.columns)
        return _pesos_a_tipos(W, meta, ref.tipos).set_axis(B.columns, axis=1)
