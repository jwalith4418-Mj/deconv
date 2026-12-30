"""Deconvolución por tipos sin corrección de plataforma: NNLS, DWLS y MuSiC (reimplementados como en el script 29)."""

import numpy as np
from scipy.optimize import nnls

from deconv import solvers
from deconv.metodos.base import PorMuestra, frac_arn_desde_celulas


class NNLS(PorMuestra):
    """NNLS sobre CPM con cada gen dividido por su media en la referencia (script 27). genes: 'marcadores' (600 del
    criterio por cociente) o 'expresados' (CPM ≥ 10 en algún tipo)."""

    nombre = 'nnls'

    def _una(self, ref, b, genes):
        return solvers.normalizar(solvers.nnls_escalado(ref.cpm[genes].T.to_numpy(), b.to_numpy()))


class DWLS(PorMuestra):
    """DWLS (Tsoucas et al. 2019): mínimos cuadrados ponderados con pesos 1/(S·x)² recalculados hasta converger,
    acotados por 2^j, con j elegido por estabilidad en subconjuntos de genes (como el paquete original)."""

    nombre = 'dwls'

    def __init__(self, genes=None, seed=0, n_sub=20, max_iter=200):
        super().__init__(genes)
        self.seed, self.n_sub, self.max_iter = seed, n_sub, max_iter

    def _iterar(self, S, b, x0, j):
        x = x0.copy()
        for _ in range(self.max_iter):
            w = 1 / np.clip(S @ x, 1e-12, None) ** 2
            w = np.minimum(w / w.min(), 2 ** j)
            nuevo = solvers.wls(S, b, w)
            if np.abs(nuevo - x).sum() < 1e-6 * max(x.sum(), 1e-12):
                return nuevo
            x = nuevo
        return x

    def _una(self, ref, b, genes):
        rng = np.random.default_rng(self.seed)
        S, bn = ref.cpm[genes].T.to_numpy(), b.to_numpy()
        x0, _ = nnls(S, bn, maxiter=50 * S.shape[1])
        w = 1 / np.clip(S @ x0, 1e-12, None) ** 2
        jmax = max(1, int(np.ceil(np.log2(w.max() / w.min()))))
        mejor, var_min = 1, np.inf
        for j in range(1, min(jmax, 30) + 1):
            sols = []
            for _ in range(self.n_sub):
                idx = rng.choice(len(bn), len(bn) // 2, replace=False)
                s = solvers.wls(S[idx], bn[idx], np.minimum(w[idx] / w[idx].min(), 2 ** j))
                sols.append(s / max(s.sum(), 1e-12))
            v = np.var(np.array(sols), axis=0).mean()
            if v < var_min:
                mejor, var_min = j, v
        return solvers.normalizar(self._iterar(S, bn, x0, mejor))


class MuSiC(PorMuestra):
    """MuSiC (Wang et al. 2019): NNLS ponderado iterativo con pesos 1/(σ²_residual + Σ_k p_k² · var entre muestras de
    S_gk). Trabaja en escala de célula (perfil × UMIs medios del tipo) y devuelve fracción de ARN."""

    nombre = 'music'
    genes = 'expresados'

    def __init__(self, genes=None, max_iter=100):
        super().__init__(genes)
        self.max_iter = max_iter

    def _una(self, ref, b, genes):
        tam = ref.tam.to_numpy()
        Sc = ref.cpm[genes].T.to_numpy() * tam[None, :]
        V = ref.var[genes].T.to_numpy() * tam[None, :] ** 2
        bn = b.to_numpy()
        p, _ = nnls(Sc, bn, maxiter=50 * Sc.shape[1])
        p = p / max(p.sum(), 1e-12)
        escala = bn.sum() / max((Sc @ p).sum(), 1e-12)
        for _ in range(self.max_iter):
            s2 = np.mean((bn - escala * (Sc @ p)) ** 2)
            w = 1 / (s2 + escala ** 2 * (V @ p ** 2) + 1e-12)
            nuevo = solvers.wls(Sc, bn, w)
            escala = nuevo.sum()
            nuevo = nuevo / max(nuevo.sum(), 1e-12)
            listo = np.abs(nuevo - p).sum() < 1e-5
            p = nuevo
            if listo:
                break
        return frac_arn_desde_celulas(p, tam)
