"""BayesPrism (paquete de R original) llamado por subprocess."""

import shutil
import subprocess
import tempfile
from importlib import resources
from pathlib import Path

import pandas as pd
from scipy.io import mmwrite

from deconv.metodos.base import Metodo, como_tabla


class BayesPrism(Metodo):
    """Corre BayesPrism (Danko-Lab/BayesPrism) sobre células submuestreadas de `ref.celulas` (`celulas_por_tipo` por
    tipo) y el bulk crudo (conteos o valores de microarray, sin pasar a CPM). Devuelve theta final por tipo, que es
    fracción de ARN.

    comando: cómo llamar a Rscript, p. ej. ['apptainer', 'exec', '--bind', '/scratch', 'r-ver.sif', 'Rscript'].
    rlib: carpeta de librerías de R con BayesPrism instalado (se agrega a .libPaths()).
    dir_trabajo: dónde escribir los insumos; tiene que ser visible desde el contenedor si se usa uno.
    """

    nombre = 'bayesprism'
    genes = 'todos'

    def __init__(self, comando=('Rscript',), rlib='', celulas_por_tipo=300, seed=0, n_cores=8, dir_trabajo=None,
                 conservar=False):
        super().__init__()
        self.comando, self.rlib = list(comando), rlib
        self.celulas_por_tipo, self.seed, self.n_cores = celulas_por_tipo, seed, n_cores
        self.dir_trabajo, self.conservar = dir_trabajo, conservar

    def estimar(self, ref, bulk):
        if ref.celulas is None:
            raise ValueError("BayesPrism necesita ref.celulas (conteos por célula)")
        self.info_ = {}
        bulk = como_tabla(bulk)
        cel = ref.celulas
        k = pd.Series(cel.tipo).isin(ref.tipos).to_numpy()
        from deconv.referencia import Celulas
        cel = Celulas(cel.X[k], cel.genes, cel.tipo[k], cel.muestra[k]).submuestrear(self.celulas_por_tipo, self.seed)
        genes = cel.genes.intersection(bulk.index)
        d = Path(tempfile.mkdtemp(prefix='bayesprism_', dir=self.dir_trabajo))
        try:
            mmwrite(str(d / "sc.mtx"), cel.X[:, cel.genes.get_indexer(genes)])
            pd.Series(genes, name='gen').to_csv(d / "genes.csv", index=False)
            pd.Series(cel.tipo, name='tipo').to_csv(d / "tipos.csv", index=False)
            bulk.loc[genes].T.to_csv(d / "bulk.csv")
            script = resources.files('deconv') / 'r' / 'bayesprism.R'
            shutil.copy(script, d / "bayesprism.R")
            r = subprocess.run(self.comando + [str(d / "bayesprism.R"), str(d), self.rlib, str(self.n_cores)],
                               capture_output=True, text=True)
            self.info_['salida'] = r.stdout[-2000:]
            if r.returncode != 0:
                raise RuntimeError(f"BayesPrism falló:\n{r.stderr[-3000:]}")
            theta = pd.read_csv(d / "theta.csv", index_col=0)
        finally:
            if not self.conservar:
                shutil.rmtree(d, ignore_errors=True)
            else:
                self.info_['dir'] = d
        est = theta.T
        est.columns = bulk.columns
        return est.reindex(ref.tipos).fillna(0.0)
