"""Métodos que corrigen la diferencia entre plataformas (referencia unicelular vs. bulk): Bisque, DeMixSC y un factor
multiplicativo por gen (scripts 31 y 37)."""

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from scipy.sparse import csr_matrix

from deconv import solvers
from deconv.metodos.base import Metodo
from deconv.metodos.clasicos import NNLS


class Bisque(Metodo):
    """Bisque (Jew et al. 2020), modo semisupervisado, reimplementado fiel a cozygene/bisque (reference_based.R).

    Referencia = media por tipo del CPM por célula en los genes elegidos (necesita `ref.celulas`). Y.train = referencia
    × proporciones de células de cada muestra de la referencia. Cada gen del bulk se estandariza entre muestras y se
    lleva a la media y al desvío de Y.train; después, NNLS con suma 1. Devuelve fracción de ARN.

    Paso a fracción de ARN: con la transformación, el bulk queda en la escala de Y.train y p es fracción de células, así
    que se multiplica por los UMIs por célula del tipo en todos los genes de la referencia (no solo en los elegidos).
    Sin transformar, el bulk está normalizado dentro de los genes elegidos y p ya es la fracción del ARN de esos genes:
    se divide por la parte del ARN del tipo que cae en ellos.

    Ojo de diseño: la transformación es la misma para toda la cohorte, así que no borra diferencias DENTRO de ella;
    lleva la composición MEDIA de la cohorte hacia la de la referencia. Hace falta más de una muestra.
    transformar=False es el control: el mismo NNLS con suma 1 sin transformar.
    """

    nombre = 'bisque'

    def __init__(self, genes=None, transformar=True):
        super().__init__(genes)
        self.transformar = transformar

    def _estimar(self, ref, B, genes):
        cel = ref.celulas
        if cel is None:
            raise ValueError("Bisque necesita ref.celulas (conteos por célula)")
        genes = [g for g in genes if g in set(cel.genes)]
        tipos = list(ref.tipos)
        k = np.isin(cel.tipo, tipos)
        X = cel.X[k][:, cel.genes.get_indexer(genes)]
        tipo = cel.tipo[k]
        tot = np.asarray(X.sum(axis=1)).ravel()
        en_ref = cel.genes.get_indexer(ref.genes.intersection(cel.genes))
        tot_ref = np.asarray(cel.X[k][:, en_ref].sum(axis=1)).ravel()  # UMIs por célula en todos los genes de ref
        ok = tot > 0  # Bisque se detiene si una célula no tiene conteos en esos genes; acá se descartan
        Xc = csr_matrix(X[ok].multiply(1e6 / tot[ok][:, None]))
        R = np.column_stack([np.asarray(Xc[tipo[ok] == t].mean(axis=0)).ravel() for t in tipos])
        tam = np.array([tot_ref[ok][tipo[ok] == t].mean() for t in tipos])
        if not self.transformar:
            tam = tam / np.array([tot[ok][tipo[ok] == t].mean() for t in tipos])
        Bg = B.loc[genes]
        Bg = Bg / Bg.sum() * 1e6
        if self.transformar:
            if Bg.shape[1] < 2:
                raise ValueError("Bisque necesita al menos 2 muestras bulk")
            if len(ref.muestras) < 2:
                raise ValueError("Bisque necesita al menos 2 muestras en la referencia (con una sola, todas las "
                                 "muestras bulk darían la misma composición)")
            Ytr = R @ ref.proporciones_por_muestra().loc[tipos].to_numpy()
            Y = np.full(Bg.shape, np.nan)
            for i in range(len(genes)):
                x = Bg.iloc[i].to_numpy()
                sd = x.std(ddof=1)
                if x.sum() <= 0 or not np.isfinite(sd) or sd == 0:
                    continue
                y = Ytr[i]
                ys = np.sqrt(((y - y.mean()) ** 2).sum() / (len(y) + 1))
                Y[i] = (x - x.mean()) / sd * ys + y.mean()
        else:
            Y = Bg.to_numpy()
        usar = ~np.isnan(Y).any(axis=1)
        self.info_['n_genes'] = int(usar.sum())
        out = {c: solvers.normalizar(solvers.nnls_suma1(R[usar], Y[usar, j]) * tam) for j, c in enumerate(Bg.columns)}
        return pd.DataFrame(out, index=tipos)


def normalizar_cuantiles(M):
    orden = np.argsort(M, axis=0)
    medias = np.sort(M, axis=0).mean(axis=1)
    out = np.empty_like(M, dtype=float)
    for j in range(M.shape[1]):
        out[orden[:, j], j] = medias
    return out


def genes_discrepantes(entera, proto, genes_ref=None, lfc=0.75, top=5000, min_expr=1):
    """Genes "discrepantes" de DeMixSC aprendidos en un par de la misma muestra medida en las dos plataformas (o, como
    en la tesis, raíz entera vs. protoplastizada): normalización por cuantiles, escala 1e5 y |log2FC| ≥ lfc; los `top`
    de mayor media. entera, proto: genes × réplicas."""
    a = entera[(entera >= min_expr).any(axis=1)]
    b = proto[(proto >= min_expr).any(axis=1)]
    comunes = a.index.intersection(b.index)
    if genes_ref is not None:
        comunes = comunes.intersection(pd.Index(genes_ref))
    M = normalizar_cuantiles(np.hstack([a.loc[comunes].to_numpy(float), b.loc[comunes].to_numpy(float)]))
    M = M / M.sum(axis=0) * 1e5
    ma, mb = M[:, :a.shape[1]].mean(axis=1), M[:, a.shape[1]:].mean(axis=1)
    with np.errstate(divide='ignore', invalid='ignore'):
        l2 = np.log2(ma / mb)
    de = pd.DataFrame({'lfc': l2, 'base': (ma + mb) / 2}, index=comunes)
    de = de[np.abs(de['lfc']) >= lfc].sort_values('base', ascending=False)
    return set(de.index[:top])


class DeMixSC(Metodo):
    """DeMixSC (Guo et al. 2024), reimplementado de wwylab/DeMixSC: los genes discrepantes entre plataformas se dividen
    por `adj` en el bulk y en la referencia; después NNLS ponderado iterativo con peso 1/(residuo² + ajustado² + c).
    discrepantes: conjunto de genes (ver `genes_discrepantes`); vacío = sin ajuste."""

    nombre = 'demixsc'
    genes = 'expresados'

    def __init__(self, discrepantes=frozenset(), genes=None, adj=1000.0, c=2.0, iter_max=2000, eps=1e-3):
        super().__init__(genes)
        self.discrepantes = frozenset(discrepantes)
        self.adj, self.c, self.iter_max, self.eps = adj, c, iter_max, eps

    def _wnnls(self, R, y):
        est, _ = nnls(R, y, maxiter=50 * R.shape[1])
        k = R.shape[1]
        prop = est / est.sum()
        for _ in range(self.iter_max + 1):
            fit = R @ est
            w = np.sqrt(1 / ((y - fit) ** 2 + fit ** 2 + self.c))
            est, _ = nnls(R * w[:, None], y * w, maxiter=50 * k)
            nueva = est / est.sum()
            if np.abs(nueva - prop).sum() < k * self.eps:
                return nueva
            prop = nueva
        return prop

    def _estimar(self, ref, B, genes):
        S = ref.cpm[genes].T.to_numpy() / 1e6 * 1e5
        fac = np.array([1 / self.adj if g in self.discrepantes else 1.0 for g in genes])
        self.info_['n_discrepantes'] = int((fac < 1).sum())
        out = {}
        for c in B.columns:
            y = B.loc[genes, c].to_numpy(float)
            y = y / y.sum() * 1e5
            out[c] = self._wnnls(S * fac[:, None], y * fac)
        return pd.DataFrame(out, index=ref.tipos)


class FactorGen(Metodo):
    """Factor de plataforma multiplicativo por gen, a_g, estimado junto con las composiciones (script 37):
        x_s = NNLS(b_s / a)                     (composición con a fijo)
        a_g = Σ_s b_gs f_gs / Σ_s f_gs²,  f_s = S x_s     (factor con x fijo)
    a se normaliza a mediana 1 y se recorta a `recorte`. Se aprende con NNLS por tipos sobre `genes` y se aplica al
    bulk antes de correr `base` (cualquier otro método; por defecto NNLS).

    aprender_en: bulk (genes × muestras) de la misma plataforma donde aprender a; si es None se aprende en el mismo bulk
    que se deconvoluciona (transductivo). Para evaluar sin circularidad, aprender en otras muestras.
    """

    nombre = 'factor_gen'

    def __init__(self, base=None, aprender_en=None, genes=None, n_iter=10, recorte=(0.05, 20)):
        super().__init__(genes)
        self.base = base if base is not None else NNLS()
        self.aprender_en = aprender_en
        self.n_iter, self.recorte = n_iter, recorte

    def aprender(self, S, A):
        a = pd.Series(1.0, index=S.index)
        Sn = S.to_numpy()
        for _ in range(self.n_iter):
            F = pd.DataFrame({c: Sn @ solvers.nnls_escalado(Sn, (A[c] / a).to_numpy()) for c in A.columns},
                             index=S.index)
            a = ((A * F).sum(axis=1) / (F ** 2).sum(axis=1).replace(0, np.nan)).fillna(1.0)
            a = (a / a.median()).clip(*self.recorte)
        return a

    def _estimar(self, ref, B, genes):
        if self.aprender_en is None:
            A = B
        else:
            _, A = self.preparar(ref, self.aprender_en)
            genes = [g for g in genes if g in A.index]
        a = self.aprender(ref.cpm[genes].T, A.loc[genes])
        self.info_['factor'] = a
        Bc = B.copy()
        Bc.loc[genes] = Bc.loc[genes].div(a, axis=0)
        est = self.base.estimar(ref, Bc)
        self.info_['base'] = self.base.info_
        return est
