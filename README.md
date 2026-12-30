# deconv

Deconvolución de bulk con una referencia unicelular: estima qué fracción del ARN de una muestra bulk viene de cada
tipo celular. Junta en una sola interfaz los métodos que probamos en la tesis (raíz de *Arabidopsis*). Además trae
bancos de prueba para compararlos.

## Instalar

```bash
git clone https://github.com/maltenzo/deconv && cd deconv
uv sync --all-extras          # o: pip install -e ".[atlas,graficos]"
uv run pytest                 # tests con un atlas sintético (segundos)
```

Desde otro proyecto: `uv add "deconv @ git+https://github.com/maltenzo/deconv"` (o `--editable` con una copia local).

## Uso en 5 líneas

```python
from deconv import Referencia, metodos, evaluacion

ref = Referencia.desde_anndata(adata, tipo='celltype_fine', muestra='sample', guardar_celulas=True)
est = metodos.NNLS().estimar(ref, bulk)      # bulk: genes × muestras → tipos × muestras (fracción de ARN)
res = evaluacion.comparar(metodos.catalogo(), bancos, ref)
res.resumen()                                 # métrica principal de cada banco, métodos en filas
```

## Las piezas

### `Referencia`

Guarda los conteos sumados por (muestra, tipo). Todo lo demás se calcula desde ahí: el perfil CPM por tipo, los UMIs
medios por célula, la varianza entre muestras y los marcadores. Cada método la restringe sola a los genes que tiene
en común con el bulk.

| Constructor | Desde |
|---|---|
| `Referencia.desde_anndata(adata, tipo, muestra, capa='counts')` | un AnnData con conteos crudos |
| `Referencia.desde_conteos(X, genes, tipos, muestras)` | una matriz células × genes |
| `Referencia.desde_tabla(tabla)` | una tabla (muestra, tipo) × genes con columna `n_celulas` |

Opcionales, según el método:

- `celulas=Celulas(...)`: conteos por célula. Los usan Bisque y BayesPrism. Con `guardar_celulas=True` se guardan al
  construir.
- `metaceldas=Metaceldas(meta, cpm)`: grupos de ~100 células. Los usan los métodos de grafos. Se arman con
  `Metaceldas.construir(X, genes, tipos, latente)`. Si `meta` tiene una columna `madurez`, se puede leer la madurez
  del bulk.
- `excluir`: genes que no se usan como marcadores (por ejemplo, los inducidos por la protoplastización).
- `grupos`: tipo → tejido, para resumir resultados.

`ref.con_muestras([...])` arma una referencia sin las muestras de prueba.

### Métodos (`deconv.metodos`)

Todos tienen `estimar(ref, bulk)` y devuelven fracción de ARN (tipos × muestras). Después de correr, `metodo.info_`
guarda lo que cada método expone: pesos, factores, aristas, iteraciones.

| Método | Qué hace | Necesita | Origen en la tesis |
|---|---|---|---|
| `NNLS(genes='marcadores'\|'expresados')` | NNLS con cada gen dividido por su media | — | 27, 29 |
| `DWLS()` | mínimos cuadrados con pesos 1/(S·x)², acotados por estabilidad | — | 29 |
| `MuSiC()` | NNLS ponderado por la varianza entre muestras de la referencia | ≥ 2 muestras en la ref | 29 |
| `Bisque(transformar=True)` | lleva cada gen del bulk a la escala de la referencia; NNLS con suma 1 | `celulas`; ≥ 2 muestras bulk | 31 |
| `DeMixSC(discrepantes=...)` | baja el peso de los genes discrepantes entre plataformas | genes discrepantes (`genes_discrepantes(a, b)`) | 31 |
| `FactorGen(base=..., aprender_en=...)` | aprende un factor por gen y lo aplica antes de otro método | ≥ 2 muestras de la misma plataforma | 37 |
| `MetaceldasGrafo(lam=1, genes='marcadores'\|'variables')` | un peso por metacelda, suavizado con el laplaciano del kNN. Para leer madurez, `genes='variables'` (ver abajo) | `metaceldas` | 32, 34, 36 |
| `ParesConfundibles(gamma=1)` | achica el reparto dentro de pares de tipos que el NNLS confunde | — | 35 |
| `MuestrasVecinas(mu=1, nivel='tipos'\|'metaceldas')` | todas las muestras juntas, vecinas parecidas (idea de CARD) | un orden o grafo entre muestras | 33 (prueba 4) |
| `BayesPrism(comando=[...], rlib=...)` | el paquete de R original, por subprocess | `celulas`; R con BayesPrism | 29, 30 |

`metodos.catalogo()` devuelve los métodos con la configuración de la tesis. `metodos.madurez_leida(pesos, madurez)`
lee la madurez de cada muestra a partir de los pesos de las metaceldas.

**Para leer madurez, usar `MetaceldasGrafo(genes='variables')`**: los 3000 genes que más varían dentro de cada tipo
entre sus metaceldas (`genes.variables_dentro`). Los marcadores de tipo casi no cambian con la madurez: en Brady el
Spearman sube de 0.815 a 0.941 y desaparece la meseta de las secciones jóvenes; en el control simulado baja el error.
No es el default porque empeora la estimación de tipos en un banco (GSE7636: 0.16 → 0.59). Experimentos 20 a 22 en la
rama `programas-genes`.

### Evaluación (`deconv.evaluacion`)

Un `Banco` es un bulk más lo que se sabe de él. Hay cuatro clases:

| Clase | Qué se sabe | Métrica principal |
|---|---|---|
| `verdad` | la composición de cada muestra | RMSE (y Pearson, error por tipo) |
| `esperado` | qué tejido debería dominar (FACS) | fracción en lo esperado |
| `pares` | dos condiciones que no deberían cambiar la composición | suma de \|diferencias\| (ideal ≈ 0) |
| `orden` | el orden de las muestras (secciones) | Spearman de la madurez leída |

Bancos simulados con verdad conocida:

- `mezclas_perfiles(ref)`: mezclas de los perfiles. Es el mejor caso.
- `mezclas_celulas(ref, muestras_prueba)`: pseudobulk de células de muestras que quedan afuera de la referencia.
- `secciones_madurez(ref)`: el control positivo para leer madurez, con mitades de metaceldas.

`comparar(metodos, bancos, ref)` corre todo y devuelve `Resultados`. Ahí `.por_muestra` es la tabla larga y
`.resumen()` la tabla corta. Un método que falla en un banco queda en `.errores` y no corta la comparación.

### Gráficos (`deconv.graficos`)

Un corte transversal esquemático de la raíz de *Arabidopsis*, con cada tejido coloreado por un valor (fracciones de
deconvolución, log2FC, expresión). Necesita matplotlib: `pip install "deconv[graficos]"`.

```python
from deconv import graficos

est = metodos.NNLS().estimar(ref, bulk)
graficos.desde_estimacion(est)                                   # un corte por muestra, misma escala
graficos.corte_raiz({"Cortex": 0.8, "Endodermis": 0.3}, ausentes=["Xylem Pole Pericycle"])
graficos.paneles({"WT": dict_wt, "mutante": dict_mut}, etiqueta_barra="señal")
```

Las claves son las etiquetas del atlas (`celltype_fine`). `ausentes` marca tejidos que no existen en la muestra
(punteados). Es un esquema, no está a escala.

### Datos de juguete (`deconv.sintetico`)

`sintetico.referencia()` arma un atlas inventado con los 12 tipos de la raíz y `sintetico.mezclas(ref)` un bulk con
fracciones conocidas. Sirven para probar el paquete sin datos y son la base de los notebooks.

## Ejemplos

`examples/notebooks/` tiene tres notebooks con datos inventados, ejecutables sin bajar nada
(`uv sync --group ejemplos && uv run jupyter lab`):

1. `01_inicio_rapido`: de un bulk a las fracciones por tipo, paso a paso.
2. `02_comparar_metodos`: bancos, `comparar`, y cómo sumar un método propio.
3. `03_corte_raiz`: dibujar los resultados sobre el corte de la raíz.

## Validación contra la tesis

Los métodos se validaron contra los números de la tesis (raíz de *Arabidopsis*, atlas de Shahan et al. 2022): coinciden
exactos o a menos de 0.0005, salvo Bisque, donde el paquete corrige el paso a fracción de ARN. Los scripts de
validación usan datos que no están en este repo.

## Sumar un método

```python
from deconv.metodos import PorMuestra

class MiMetodo(PorMuestra):
    nombre = 'mi_metodo'
    genes = 'marcadores'                  # o 'expresados', 'todos', o una lista

    def _una(self, ref, b, genes):        # ref ya restringida al bulk; b = CPM de una muestra en `genes`
        S = ref.cpm[genes].T.to_numpy()   # genes × tipos
        ...
        return fracciones                 # array en el orden de ref.tipos
```

Si el método necesita todas las muestras juntas, heredá de `Metodo` y definí `_estimar(ref, B, genes)`, que devuelve
tipos × muestras.

## Licencia

MIT. Ver `LICENSE`.
