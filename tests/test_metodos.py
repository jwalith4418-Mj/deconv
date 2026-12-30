import numpy as np
import pandas as pd
import pytest
from scipy.optimize import nnls

from deconv import evaluacion, metodos, solvers

TOL = 0.02


def _err(est, F):
    return float((est - F.reindex(est.index)).abs().max().max())


def test_fista_igual_a_nnls():
    rng = np.random.default_rng(1)
    X, b = rng.random((60, 8)), rng.random(60)
    x_ex, _ = nnls(X, b)
    x_fi = solvers.nnls_laplaciano(X, b, np.zeros((8, 8)), 0.0)
    assert np.allclose(x_ex, x_fi, atol=1e-4)


def test_nnls_suma1():
    rng = np.random.default_rng(2)
    S = rng.random((50, 4))
    p = np.array([.1, .2, .3, .4])
    assert np.allclose(solvers.nnls_suma1(S, S @ p), p, atol=1e-6)


def test_referencia(ref):
    assert list(ref.tipos) == ['A', 'B', 'C', 'D', 'E']
    assert np.allclose(ref.cpm.sum(axis=1), 1e6)
    r = ref.restringir(ref.genes[:100])
    assert np.allclose(r.cpm.sum(axis=1), 1e6) and len(r.genes) == 100
    assert np.isclose(ref.composicion.sum(), 1)
    assert len(ref.seleccionar('marcadores')) > 0


@pytest.mark.parametrize('metodo', [metodos.NNLS(), metodos.NNLS(genes='expresados'), metodos.DWLS(),
                                    metodos.MuSiC(), metodos.DeMixSC(), metodos.ParesConfundibles(gamma=0),
                                    metodos.MuestrasVecinas(mu=0)])
def test_recupera_mezcla_exacta(ref, mezcla, metodo):
    B, F = mezcla
    est = metodo.estimar(ref, B)
    assert np.allclose(est.sum(), 1)
    assert _err(est, F) < TOL, metodo


def test_bisque_control_sin_transformar(ref, mezcla):
    B, F = mezcla
    est = metodos.Bisque(transformar=False).estimar(ref, B)
    assert _err(est, F) < 0.05  # perfil = media del CPM por célula, no exactamente el perfil de la mezcla


def test_bisque_corre(ref, mezcla):
    est = metodos.Bisque().estimar(ref, mezcla[0])
    assert np.allclose(est.sum(), 1)


def test_factor_gen_corrige_distorsion(ref, mezcla):
    B, F = mezcla
    rng = np.random.default_rng(3)
    a = pd.Series(rng.lognormal(0, 0.7, len(B)), index=B.index)  # distorsión de plataforma por gen
    Bd = B.mul(a, axis=0)
    sin = _err(metodos.NNLS().estimar(ref, Bd), F)
    con = _err(metodos.FactorGen().estimar(ref, Bd), F)
    assert con < sin


def test_metaceldas_grafo(ref, mezcla):
    B, F = mezcla
    for lam in [0, 1]:
        m = metodos.MetaceldasGrafo(lam=lam, genes='todos')
        est = m.estimar(ref, B)
        assert _err(est, F) < 0.05, lam
        assert m.info_['pesos'].shape[1] == B.shape[1]


def test_metaceldas_genes_variables_leen_mejor_la_madurez(ref):
    """Los marcadores de tipo no cambian con la madurez y no la leen (en este atlas, Spearman negativo). Con
    genes='variables' (varianza dentro de cada tipo) se eligen los genes de madurez (100–180) y la lectura es casi
    perfecta."""
    from scipy.stats import spearmanr
    from deconv import evaluacion
    ref_a, sim = evaluacion.secciones_madurez(ref, n=10, sigma=0.1, ruido=0.5, seed=0)
    orden = sim.orden['simulada']
    rho, error = {}, {}
    for genes in ['marcadores', 'variables']:
        m = metodos.MetaceldasGrafo(lam=0, genes=genes, n_variables=120)
        m.estimar(ref_a, sim.bulk)
        lect = metodos.madurez_leida(m.info_['pesos'], ref_a.metaceldas.meta['madurez'])[orden]
        rho[genes] = spearmanr(range(len(orden)), lect).statistic
        error[genes] = float((lect - sim.verdad_madurez[orden]).abs().mean())
    assert rho['variables'] > 0.9 and rho['marcadores'] < 0.5
    assert error['variables'] < error['marcadores']


def test_variables_dentro_elige_genes_de_madurez(ref):
    from deconv import genes as _genes
    mc = ref.metaceldas
    sel = _genes.variables_dentro(mc.cpm, mc.meta['tipo'], n=80)
    assert sum(100 <= int(g[1:]) < 180 for g in sel) >= 50          # por azar serían ~16 (80 de 400 genes)


def test_metaceldas_genes_variables_sin_metaceldas_falla(ref, mezcla):
    B, _ = mezcla
    with pytest.raises(ValueError, match='metaceldas'):
        metodos.MetaceldasGrafo(genes='variables').estimar(ref.con(metaceldas=None), B)


def test_muestras_vecinas_mu0_igual_a_metaceldas(ref, mezcla):
    B, _ = mezcla
    a = metodos.MetaceldasGrafo(lam=1, genes='todos').estimar(ref, B)
    b = metodos.MuestrasVecinas(mu=0, lam=1, nivel='metaceldas', genes='todos').estimar(ref, B)
    assert np.allclose(a, b, atol=1e-3)


def test_muestras_vecinas_suaviza(ref):
    # cadena de 6 muestras con composición que cambia de a poco + ruido: μ > 0 baja el error
    rng = np.random.default_rng(4)
    F = pd.DataFrame({f's{k}': np.array([.5 - .07 * k, .1, .1, .1, .2 + .07 * k]) for k in range(6)},
                     index=ref.tipos)
    B = (ref.cpm.T @ F) * rng.lognormal(0, 1.0, (len(ref.genes), 6))
    e0 = _err(metodos.MuestrasVecinas(mu=0).estimar(ref, B), F)
    e1 = _err(metodos.MuestrasVecinas(mu=0.3).estimar(ref, B), F)
    assert e1 < e0


def test_genes_discrepantes():
    rng = np.random.default_rng(5)
    a = pd.DataFrame(rng.poisson(50, (200, 2)), index=[f'g{i}' for i in range(200)])
    b = a.copy()
    b.iloc[:10] *= 8
    d = metodos.genes_discrepantes(a, b)
    assert {f'g{i}' for i in range(10)} <= d


def test_comparar_y_simulacion(ref):
    banco = evaluacion.mezclas_perfiles(ref, n=5, ruido=0.1)
    refA, sec = evaluacion.secciones_madurez(ref, n=6)
    refB, cel = evaluacion.mezclas_celulas(ref, ['m3'], n=4, celulas_por_mezcla=500)
    res = evaluacion.comparar({'nnls': metodos.NNLS(genes='todos'),
                               'grafo': metodos.MetaceldasGrafo(lam=0.1, genes='todos'),
                               'bisque': metodos.Bisque()}, [banco, sec, cel], ref, verbose=False)
    r = res.resumen()
    assert r.loc['nnls', 'simulado_perfiles (rmse)'] < 0.05
    assert r.loc['grafo', 'secciones_simuladas (spearman)'] > 0.8
    # la referencia sin las muestras de prueba no tiene metaceldas (se armaron con todas): el error queda registrado
    assert set(res.errores) == {('simulado_celulas', 'grafo')}
    assert r.loc['bisque', 'simulado_celulas (rmse)'] < 0.1


def test_bisque_fraccion_de_arn_con_tipos_de_distinto_tamano():
    """Tipos con distinto tamaño y distinta parte del ARN en marcadores: Bisque (con y sin transformar) tiene que
    devolver fracción de ARN total, no de ARN de marcadores."""
    import numpy as np
    import pandas as pd
    from deconv import Referencia, metodos
    rng = np.random.default_rng(0)
    tipos, n_genes, n_cel = ['A', 'B', 'C'], 300, 300
    base = rng.gamma(1.0, 1.0, n_genes)
    X, tipo, muestra = [], [], []
    for k, (t, umis, fuerza) in enumerate(zip(tipos, [500, 2000, 6000], [30, 8, 3])):
        perfil = base.copy()
        perfil[20 * k: 20 * (k + 1)] *= fuerza
        X += [rng.poisson(perfil / perfil.sum() * umis) for _ in range(n_cel)]
        tipo += [t] * n_cel
        muestra += list(rng.choice(['m1', 'm2', 'm3'], n_cel, p=[.30 + .03 * k, .34, .36 - .03 * k]))
    genes = [f"G{i:03d}" for i in range(n_genes)]
    ref = Referencia.desde_conteos(np.array(X), genes, tipo, muestra, guardar_celulas=True, min_celulas=50)
    # composición media = la que la transformación toma como centro (media de las muestras de la referencia, en ARN)
    centro = ref.proporciones_por_muestra().mean(axis=1) * ref.tam
    F = pd.DataFrame(rng.dirichlet(200 * (centro / centro.sum()).to_numpy(), size=40).T, index=ref.tipos)
    bulk = ref.cpm.T @ F
    for transformar, tol in [(False, 0.02), (True, 0.02)]:
        est = metodos.Bisque(transformar=transformar).estimar(ref, bulk)
        assert np.abs(est.mean(axis=1) - F.mean(axis=1)).max() < tol, (transformar, est.mean(axis=1), F.mean(axis=1))


def test_bisque_pide_dos_muestras_de_referencia(ref, mezcla):
    import pytest
    from deconv import Referencia, metodos
    c = ref.celulas
    ref1 = Referencia.desde_conteos(c.X, c.genes, c.tipo, None, guardar_celulas=True, min_celulas=100)
    with pytest.raises(ValueError, match='referencia'):
        metodos.Bisque().estimar(ref1, mezcla[0])
