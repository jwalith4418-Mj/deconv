import matplotlib
import pytest

matplotlib.use('Agg')

from deconv import metodos, sintetico  # noqa: E402
from deconv import graficos  # noqa: E402


def test_sintetico_recuperado_por_nnls():
    ref = sintetico.referencia(cel_por_tipo=120)
    bulk, verdad = sintetico.mezclas(ref, n=3)
    est = metodos.NNLS().estimar(ref, bulk)
    assert (est - verdad).abs().max().max() < 1e-6


def test_corte_identidad_y_valores():
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    assert graficos.corte_raiz(None, ax, leyenda=True) is None
    sm = graficos.corte_raiz({'Cortex': 1.0, 'Endodermis': 0.2}, ax, ausentes=['Endodermis'], colorbar=False)
    assert sm is not None
    plt.close(fig)


def test_etiqueta_desconocida_avisa():
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    with pytest.warns(UserWarning, match='sin región'):
        graficos.corte_raiz({'Cortex': 1.0, 'Raro': 0.5}, ax, colorbar=False)
    plt.close(fig)


def test_desde_estimacion():
    import matplotlib.pyplot as plt
    ref = sintetico.referencia(cel_por_tipo=120)
    bulk, _ = sintetico.mezclas(ref, n=3)
    fig = graficos.desde_estimacion(metodos.NNLS().estimar(ref, bulk))
    assert len(fig.axes) == 4  # 3 cortes + barra de color
    plt.close(fig)
