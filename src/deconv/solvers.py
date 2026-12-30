"""Problemas de optimización que comparten los métodos: NNLS escalado, mínimos cuadrados ponderados, NNLS con suma 1 y
NNLS con penalización cuadrática (FISTA), en versión vector y matriz."""

import numpy as np
from scipy.optimize import nnls


def escalar(S, b):
    """Divide cada gen por su media en la referencia; si no, los genes muy expresados dominan el ajuste.
    S: genes × columnas, b: genes (o genes × muestras). Arrays o DataFrames."""
    S = np.asarray(S, dtype=float)
    w = S.mean(axis=1)
    w[w == 0] = 1
    b = np.asarray(b, dtype=float)
    return S / w[:, None], (b / w if b.ndim == 1 else b / w[:, None]), w


def nnls_escalado(S, b):
    """NNLS con genes escalados (el del script 27). Devuelve coeficientes sin normalizar."""
    A, y, _ = escalar(S, b)
    x, _ = nnls(A, y, maxiter=50 * A.shape[1])
    return x


def normalizar(x):
    x = np.clip(np.asarray(x, dtype=float), 0, None)
    s = x.sum()
    return x / s if s > 0 else x


def wls(S, b, w):
    """NNLS ponderado: min Σ w_g (b_g − S_g·x)², x ≥ 0."""
    sw = np.sqrt(w)
    x, _ = nnls(S * sw[:, None], b * sw, maxiter=50 * S.shape[1])
    return x


def nnls_suma1(S, y):
    """min ‖S p − y‖ con p ≥ 0 y Σp = 1 (NNLS con una fila de penalización grande, equivalente a lsei de Bisque)."""
    lam = 1e3 * np.linalg.norm(S) / np.sqrt(S.shape[1])
    A = np.vstack([S, lam * np.ones((1, S.shape[1]))])
    p, _ = nnls(A, np.append(y, lam), maxiter=50 * S.shape[1])
    return p / p.sum()


def _autovalor_max(Q, n_iter=50):
    v = np.ones(Q.shape[0])
    for _ in range(n_iter):
        v = Q @ v
        v /= np.linalg.norm(v)
    return float(v @ Q @ v)


def nnls_laplaciano(X, b, L, lam, tol=1e-7, max_iter=20000):
    """min ‖b − X w‖² + λ wᵀ L w con w ≥ 0, por gradiente proyectado acelerado (FISTA) sobre Q = XᵀX + λL
    (el resolver del script 32). Con λ = 0 es NNLS."""
    Q = X.T @ X + (lam * L if lam else 0)
    c = X.T @ b
    paso = 1 / _autovalor_max(Q)
    x = np.zeros(Q.shape[0])
    y, t = x.copy(), 1.0
    for _ in range(max_iter):
        xn = np.maximum(0, y - paso * (Q @ y - c))
        tn = (1 + np.sqrt(1 + 4 * t * t)) / 2
        y = xn + (t - 1) / tn * (xn - x)
        if np.linalg.norm(xn - x) <= tol * max(np.linalg.norm(xn), 1e-12):
            return xn
        x, t = xn, tn
    return x


def nnls_conjunto(X, B, L, lam, Lm, mu, tol=1e-7, max_iter=20000):
    """Todas las muestras juntas (script 33, prueba 4):
        min Σ_k ‖b_k − X w_k‖² + λ Σ_k w_kᵀ L w_k + μ tr(W Lm Wᵀ),  W ≥ 0,
    con Lm el laplaciano del grafo entre muestras (tr(W Lm Wᵀ) = Σ_(k~l) ‖w_k − w_l‖²). Gradiente en forma de matriz:
    XᵀX W − XᵀB + λ L W + μ W Lm. Devuelve (W, iteraciones)."""
    Q = X.T @ X + (lam * L if lam else 0)
    C = X.T @ B
    paso = 1 / (_autovalor_max(Q) + mu * (np.linalg.eigvalsh(Lm).max() if mu else 0))
    W = np.zeros_like(C)
    Y, t = W.copy(), 1.0
    for it in range(max_iter):
        G = Q @ Y - C
        if mu:
            G = G + mu * Y @ Lm
        Wn = np.maximum(0, Y - paso * G)
        tn = (1 + np.sqrt(1 + 4 * t * t)) / 2
        Y = Wn + (t - 1) / tn * (Wn - W)
        if np.linalg.norm(Wn - W) <= tol * max(np.linalg.norm(Wn), 1e-12):
            return Wn, it + 1
        W, t = Wn, tn
    return W, max_iter
