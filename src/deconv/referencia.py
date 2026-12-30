"""La referencia unicelular: conteos sumados por (muestra, tipo), y opcionalmente células y metaceldas.

Todo lo que usan los métodos (perfil CPM por tipo, UMIs medios por célula, varianza entre muestras, marcadores) se
calcula sobre los genes comunes con el bulk: `ref.restringir(genes)` devuelve una referencia con el CPM renormalizado
en esos genes, como hacía la clase Referencia del script 29.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from deconv import genes as _genes

MIN_CELULAS = 200


@dataclass
class Celulas:
    """Conteos por célula (células × genes, disperso), con tipo y muestra. Lo usan Bisque y BayesPrism."""
    X: csr_matrix
    genes: pd.Index
    tipo: np.ndarray
    muestra: np.ndarray

    def __post_init__(self):
        self.X = csr_matrix(self.X)
        self.genes = pd.Index(self.genes)
        self.tipo = np.asarray(self.tipo).astype(str)
        self.muestra = np.asarray(self.muestra).astype(str)

    def submuestrear(self, por_tipo, seed=0):
        rng = np.random.default_rng(seed)
        elegidas = []
        for t in np.unique(self.tipo):
            pos = np.where(self.tipo == t)[0]
            elegidas += list(rng.choice(pos, min(por_tipo, len(pos)), replace=False))
        e = np.sort(elegidas)
        return Celulas(self.X[e], self.genes, self.tipo[e], self.muestra[e])


@dataclass
class Metaceldas:
    """Grupos de ~100 células parecidas dentro de cada tipo. meta: una fila por metacelda con 'tipo', las coordenadas del
    latente en columnas z0, z1, … y opcionalmente 'madurez'; cpm: metaceldas × genes."""
    meta: pd.DataFrame
    cpm: pd.DataFrame
    _incidencia: dict = field(default_factory=dict, repr=False)

    @classmethod
    def construir(cls, X, genes, tipos, latente, cel_por_meta=100, min_celulas=MIN_CELULAS, seed=0):
        """Dentro de cada tipo (≥ min_celulas), k-means en el latente con ~cel_por_meta células por metacelda;
        perfil = suma de conteos → CPM (script 32)."""
        from sklearn.cluster import KMeans
        X = csr_matrix(X)
        tipos = np.asarray(tipos).astype(str)
        latente = np.asarray(latente)
        n = pd.Series(tipos).value_counts()
        filas, perf, cents = [], [], []
        for t in n.index[n >= min_celulas]:
            pos = np.where(tipos == t)[0]
            k = max(2, len(pos) // cel_por_meta)
            lab = KMeans(n_clusters=k, n_init=3, random_state=seed).fit_predict(latente[pos])
            for j in range(k):
                p = pos[lab == j]
                filas.append({'tipo': t, 'n_celulas': len(p)})
                cents.append(latente[p].mean(axis=0))
                perf.append(np.asarray(X[p].sum(axis=0)).ravel())
        meta = pd.DataFrame(filas)
        meta.index = [f"{t}|{i}" for i, t in enumerate(meta['tipo'])]
        meta = meta.join(pd.DataFrame(np.vstack(cents), index=meta.index,
                                      columns=[f"z{i}" for i in range(latente.shape[1])]))
        P = pd.DataFrame(np.vstack(perf), columns=pd.Index(genes), index=meta.index)
        return cls(meta, P.div(P.sum(axis=1), axis=0) * 1e6)

    def latente(self):
        return self.meta[[c for c in self.meta.columns if c[:1] == 'z' and c[1:].isdigit()]].to_numpy()

    def incidencia(self, k=10):
        """Matriz de incidencia (aristas × metaceldas) del kNN simétrico en el latente, pesos 1 (script 32)."""
        if k not in self._incidencia:
            from scipy.sparse import coo_matrix
            from sklearn.neighbors import NearestNeighbors
            Z = self.latente()
            _, ind = NearestNeighbors(n_neighbors=k + 1).fit(Z).kneighbors(Z)
            a = np.array(sorted({(min(i, j), max(i, j)) for i in range(len(Z)) for j in ind[i, 1:]}))
            m = len(a)
            self._incidencia[k] = coo_matrix((np.tile([1.0, -1.0], m), (np.repeat(np.arange(m), 2), a.ravel())),
                                             shape=(m, len(Z))).tocsr()
        return self._incidencia[k]

    def laplaciano(self, k=10):
        B = self.incidencia(k)
        return (B.T @ B).toarray(), float(B.multiply(B).sum())


class Referencia:
    """por_muestra: conteos sumados, índice (muestra, tipo) × genes; n_celulas: células por (muestra, tipo).

    excluir: genes que no se usan como marcadores (p. ej. los inducidos por la protoplastización).
    grupos: tipo → tejido, para resumir resultados.
    cpm_sobre: 'comunes' (por defecto, como el 29) renormaliza el CPM de cada tipo sobre los genes comunes con el
        bulk; 'todos' (como el 36/37) lo deja sobre todos los genes de la referencia.
    """

    def __init__(self, por_muestra, n_celulas, *, excluir=frozenset(), min_celulas=MIN_CELULAS, celulas=None,
                 metaceldas=None, grupos=None, cpm_sobre='comunes', _umis=None):
        if cpm_sobre not in ('comunes', 'todos'):
            raise ValueError("cpm_sobre: 'comunes' o 'todos'")
        self.cpm_sobre = cpm_sobre
        por_muestra = por_muestra.astype(float)
        por_muestra.index = por_muestra.index.set_names(['muestra', 'tipo'])
        self.por_muestra = por_muestra
        self.n_celulas = pd.Series(n_celulas, index=por_muestra.index).astype(float)
        n = self.n_celulas.groupby(level='tipo').sum()
        self.tipos = pd.Index(sorted(n.index[n >= min_celulas]))
        self.excluir = frozenset(excluir)
        self.min_celulas = min_celulas
        self.celulas = celulas
        self.metaceldas = metaceldas
        self.grupos = grupos
        # UMIs totales por tipo en todos los genes (composición de ARN de la referencia); no cambia al restringir
        self._umis = _umis if _umis is not None else por_muestra.sum(axis=1).groupby(level='tipo').sum()
        self._cache = {}

    # --- constructores ---------------------------------------------------------------------------------------

    @classmethod
    def desde_tabla(cls, tabla, columna_n='n_celulas', muestras=None, **kw):
        """Tabla (muestra, tipo) × genes con una columna de número de células (como ref_muestra_tipo.parquet)."""
        if muestras is not None:
            tabla = tabla[tabla.index.get_level_values(0).isin(list(muestras))]
        return cls(tabla.drop(columns=columna_n), tabla[columna_n], **kw)

    @classmethod
    def desde_conteos(cls, X, genes, tipos, muestras=None, guardar_celulas=False, **kw):
        """X: células × genes (conteos crudos)."""
        X = csr_matrix(X)
        tipos = np.asarray(tipos).astype(str)
        muestras = np.repeat('todas', len(tipos)) if muestras is None else np.asarray(muestras).astype(str)
        df = pd.DataFrame({'m': muestras, 't': tipos})
        idx = df.groupby(['m', 't']).indices
        suma = pd.DataFrame({k: np.asarray(X[pos].sum(axis=0)).ravel() for k, pos in idx.items()}, index=genes).T
        n = pd.Series({k: len(pos) for k, pos in idx.items()})
        suma.index = n.index = pd.MultiIndex.from_tuples(list(idx), names=['muestra', 'tipo'])
        cel = Celulas(X, genes, tipos, muestras) if guardar_celulas else None
        return cls(suma, n, celulas=cel, **kw)

    @classmethod
    def desde_anndata(cls, adata, tipo, muestra=None, capa='counts', **kw):
        X = adata.layers[capa] if capa else adata.X
        m = adata.obs[muestra].astype(str).to_numpy() if muestra else None
        return cls.desde_conteos(X, adata.var_names, adata.obs[tipo].astype(str).to_numpy(), m, **kw)

    def _copia(self, por_muestra, n_celulas, **cambios):
        kw = dict(excluir=self.excluir, min_celulas=self.min_celulas, celulas=self.celulas,
                  metaceldas=self.metaceldas, grupos=self.grupos, cpm_sobre=self.cpm_sobre, _umis=self._umis)
        kw.update(cambios)
        return Referencia(por_muestra, n_celulas, **kw)

    def con_muestras(self, muestras):
        """Referencia solo con esas muestras (p. ej. sin las muestras de prueba). Las células se filtran; las
        metaceldas no (se arman con todas las muestras), así que se descartan salvo que se pasen de nuevo."""
        m = self.por_muestra.index.get_level_values('muestra').isin(list(muestras))
        cel = None
        if self.celulas is not None:
            k = np.isin(self.celulas.muestra, list(muestras))
            cel = Celulas(self.celulas.X[k], self.celulas.genes, self.celulas.tipo[k], self.celulas.muestra[k])
        pm = self.por_muestra[m]
        return self._copia(pm, self.n_celulas[m], celulas=cel, metaceldas=None,
                           _umis=pm.sum(axis=1).groupby(level='tipo').sum())

    def con(self, **cambios):
        """Copia con algún atributo cambiado (celulas, metaceldas, grupos, excluir)."""
        return self._copia(self.por_muestra, self.n_celulas, **cambios)

    # --- vistas ----------------------------------------------------------------------------------------------

    @property
    def genes(self):
        return self.por_muestra.columns

    @property
    def muestras(self):
        return self.por_muestra.index.get_level_values('muestra').unique()

    def restringir(self, genes):
        """Referencia con el CPM renormalizado sobre `genes` (los comunes con el bulk)."""
        genes = self.genes.intersection(pd.Index(genes))
        clave = ('restringir', hash(tuple(genes)))
        if clave not in self._cache:
            self._cache[clave] = self._copia(self.por_muestra[genes], self.n_celulas)
        return self._cache[clave]

    def _memo(self, nombre, f):
        if nombre not in self._cache:
            self._cache[nombre] = f()
        return self._cache[nombre]

    @property
    def suma(self):
        """Conteos sumados por tipo (tipos × genes), solo tipos con ≥ min_celulas."""
        return self._memo('suma', lambda: self.por_muestra.groupby(level='tipo').sum().loc[self.tipos])

    @property
    def cpm(self):
        """Perfil por tipo (tipos × genes, CPM sobre los genes de esta referencia o sobre todos; ver cpm_sobre)."""
        def f():
            tot = self.suma.sum(axis=1) if self.cpm_sobre == 'comunes' else self._umis.loc[self.tipos]
            return self.suma.div(tot, axis=0) * 1e6
        return self._memo('cpm', f)

    @property
    def tam(self):
        """UMIs medios por célula de cada tipo en estos genes (para pasar entre fracción de ARN y de células)."""
        n = self.n_celulas.groupby(level='tipo').sum()
        return self._memo('tam', lambda: self.suma.sum(axis=1) / n.loc[self.tipos])

    @property
    def var(self):
        """Varianza entre muestras del perfil CPM de cada tipo (tipos × genes), para MuSiC."""
        def f():
            r = self.por_muestra.loc[self.por_muestra.index.get_level_values('tipo').isin(self.tipos)]
            r = r.div(r.sum(axis=1), axis=0) * 1e6
            return r.groupby(level='tipo').var().reindex(self.tipos).fillna(0)
        return self._memo('var', f)

    @property
    def composicion(self):
        """Fracción de ARN de cada tipo en la referencia (UMIs en todos los genes)."""
        u = self._umis.reindex(self.tipos).fillna(0)
        return u / u.sum()

    def proporciones_por_muestra(self):
        """Fracción de células de cada tipo en cada muestra (tipos × muestras)."""
        n = self.n_celulas.unstack('muestra').reindex(self.tipos).fillna(0)
        return n / n.sum()

    def seleccionar(self, seleccion='marcadores', **kw):
        """Genes por nombre de criterio ('marcadores', 'expresados', 'todos') o lista. Los marcadores excluyen
        `self.excluir`."""
        if isinstance(seleccion, str) and not kw:
            return self._memo(('sel', seleccion),
                              lambda: _genes.resolver(seleccion, self.cpm, excluir=self.excluir))
        return _genes.resolver(seleccion, self.cpm, excluir=self.excluir, **kw)

    def a_grupos(self, est):
        """Suma las filas de una estimación (tipos × muestras) por tejido."""
        if self.grupos is None:
            raise ValueError("la referencia no tiene `grupos`")
        return est.groupby(est.index.map(lambda t: self.grupos.get(t, t))).sum()

    def __repr__(self):
        extra = [n for n, v in [('células', self.celulas), ('metaceldas', self.metaceldas)] if v is not None]
        return (f"Referencia({len(self.tipos)} tipos, {len(self.genes):,} genes, {len(self.muestras)} muestras"
                f"{', con ' + ' y '.join(extra) if extra else ''})")
