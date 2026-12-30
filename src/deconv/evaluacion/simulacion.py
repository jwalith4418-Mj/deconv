"""Bancos simulados desde la referencia, con verdad conocida.

Cuidado con la circularidad: si las células (o metaceldas) de la mezcla también están en la referencia, el método
juega con ventaja. Por eso `mezclas_celulas` toma las células de las muestras que se dejan afuera de la referencia y
`secciones_madurez` divide las metaceldas en dos mitades.
"""

import numpy as np
import pandas as pd

from deconv.evaluacion.bancos import Banco
from deconv.referencia import Metaceldas


def mezclas_perfiles(ref, n=20, concentracion=5.0, ruido=0.0, seed=0, nombre='simulado_perfiles'):
    """Mezclas de los perfiles por tipo con fracciones de ARN ~ Dirichlet(concentracion · composición de la
    referencia), con ruido multiplicativo lognormal opcional por gen. Es el mejor caso: el bulk está hecho con los
    mismos perfiles que usa el método."""
    rng = np.random.default_rng(seed)
    P = ref.cpm.T  # genes × tipos
    alfa = np.clip(concentracion * ref.composicion.to_numpy() * len(ref.tipos), 0.05, None)
    F = rng.dirichlet(alfa, size=n).T  # tipos × n
    B = P.to_numpy() @ F
    if ruido:
        B = B * rng.lognormal(0, ruido, B.shape)
    cols = [f'mezcla_{i}' for i in range(n)]
    return Banco(nombre, pd.DataFrame(B, index=P.index, columns=cols), 'verdad',
                 verdad=pd.DataFrame(F, index=ref.tipos, columns=cols), notas=f'ruido lognormal σ = {ruido}')


def mezclas_celulas(ref, muestras_prueba, n=20, celulas_por_mezcla=3000, concentracion=5.0, seed=0,
                    nombre='simulado_celulas'):
    """Pseudobulk de células reales de `muestras_prueba` (que salen de la referencia), con composición de células
    ~ Dirichlet. Devuelve (referencia sin esas muestras, banco con verdad = fracción de UMIs por tipo)."""
    cel = ref.celulas
    if cel is None:
        raise ValueError("mezclas_celulas necesita ref.celulas")
    rng = np.random.default_rng(seed)
    otras = [m for m in ref.muestras if m not in set(muestras_prueba)]
    ref_entr = ref.con_muestras(otras)
    pool = np.isin(cel.muestra, list(muestras_prueba)) & np.isin(cel.tipo, ref_entr.tipos)
    tipos = [t for t in ref_entr.tipos if (pool & (cel.tipo == t)).any()]
    pos = {t: np.where(pool & (cel.tipo == t))[0] for t in tipos}
    base = np.array([len(pos[t]) for t in tipos], float)
    alfa = np.clip(concentracion * base / base.sum() * len(tipos), 0.05, None)
    bulk, verdad = {}, {}
    for i in range(n):
        k = rng.multinomial(celulas_por_mezcla, rng.dirichlet(alfa))
        filas, umis = [], {}
        for t, kt in zip(tipos, k):
            if kt:
                e = rng.choice(pos[t], kt, replace=True)
                filas.append(e)
                umis[t] = cel.X[e].sum()
        e = np.concatenate(filas)
        bulk[f'mezcla_{i}'] = np.asarray(cel.X[e].sum(axis=0)).ravel()
        tot = sum(umis.values())
        verdad[f'mezcla_{i}'] = {t: u / tot for t, u in umis.items()}
    B = pd.DataFrame(bulk, index=cel.genes)
    V = pd.DataFrame(verdad).reindex(ref_entr.tipos).fillna(0)
    return ref_entr, Banco(nombre, B, 'verdad', verdad=V, referencia=ref_entr,
                           notas=f'células de {len(muestras_prueba)} muestras fuera de la referencia')


def secciones_madurez(ref, n=10, sigma=0.1, ruido=0.0, seed=0, nombre='secciones_simuladas'):
    """Control positivo para leer madurez (control_grafo.py): las metaceldas de cada tipo se dividen en dos mitades
    alternadas; la mitad A queda como referencia y con la B se arman n secciones con composición de tipos fija
    (proporcional a las células) y, dentro de cada tipo, pesos gaussianos (σ) alrededor de la madurez (k − 0.5)/n.
    Necesita ref.metaceldas con 'madurez' y 'n_celulas' en meta. Devuelve (referencia con la mitad A, banco 'orden')."""
    mc = ref.metaceldas
    if mc is None or 'madurez' not in mc.meta:
        raise ValueError("secciones_madurez necesita ref.metaceldas con columna 'madurez'")
    meta = mc.meta
    a = (meta.groupby('tipo').cumcount() % 2 == 0).to_numpy()
    mA, mB = meta[a], meta[~a]
    madB = mB['madurez'].to_numpy()
    frac = meta.groupby('tipo')['n_celulas'].sum()
    frac = frac / frac.sum()
    CB = mc.cpm[~a].T.to_numpy()
    rng = np.random.default_rng(seed)
    secs, verdad = {}, {}
    for k in range(1, n + 1):
        mk = (k - 0.5) / n
        w = np.zeros(len(mB))
        for t, f in frac.items():
            sel = (mB['tipo'] == t).to_numpy()
            g = mB['n_celulas'].to_numpy()[sel] * np.exp(-(madB[sel] - mk) ** 2 / (2 * sigma ** 2))
            if g.sum() > 0:
                w[sel] = f * g / g.sum()
        b = CB @ w
        b = b / b.sum() * 1e6
        if ruido:
            b = b * rng.lognormal(0, ruido, len(b))
        secs[f'seccion_{k}'] = b
        verdad[f'seccion_{k}'] = (w * madB).sum() / w.sum()
    refA = ref.con(metaceldas=Metaceldas(mA, mc.cpm[a]))
    cols = list(secs)
    return refA, Banco(nombre, pd.DataFrame(secs, index=mc.cpm.columns), 'orden', orden={'simulada': cols},
                       referencia=refA, verdad_madurez=pd.Series(verdad), notas=f'σ = {sigma}, ruido = {ruido}')
