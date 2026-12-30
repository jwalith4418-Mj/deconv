"""Correr varios métodos sobre varios bancos y juntar las métricas en una tabla."""

import time
import traceback
from dataclasses import dataclass, field

import pandas as pd

from deconv.evaluacion import metricas

METRICA_PRINCIPAL = {'verdad': 'rmse', 'esperado': 'frac_esperada', 'pares': 'suma_abs_dif', 'orden': 'spearman'}


@dataclass
class Resultados:
    por_muestra: pd.DataFrame
    estimaciones: dict = field(default_factory=dict)   # (banco, método) → tipos × muestras
    info: dict = field(default_factory=dict)           # (banco, método) → info_ del método
    errores: dict = field(default_factory=dict)        # (banco, método) → traceback

    def resumen(self):
        """Métrica principal de cada banco (media sobre muestras/series), métodos en filas."""
        df = self.por_muestra
        if df.empty:
            return df
        cols = {}
        for (b, clase), d in df.groupby(['banco', 'clase']):
            m = METRICA_PRINCIPAL[clase]
            d = d[d['muestra'] != 'vs_verdad'] if clase == 'orden' else d
            cols[f'{b} ({m})'] = d.groupby('metodo')[m].mean()
        return pd.DataFrame(cols)

    def __repr__(self):
        return (f"Resultados({self.por_muestra['metodo'].nunique() if len(self.por_muestra) else 0} métodos, "
                f"{len(self.errores)} errores)")


def evaluar(est, info, banco, ref, tipos_error=()):
    if banco.clase == 'verdad':
        return metricas.m_verdad(est, banco, ref.grupos, tipos_error)
    if banco.clase == 'esperado':
        return metricas.m_esperado(est, banco, ref.grupos)
    if banco.clase == 'pares':
        return metricas.m_pares(est, banco, ref.grupos)
    return metricas.m_orden(est, banco, info, ref)


def comparar(metodos, bancos, ref=None, tipos_error=(), verbose=True):
    """metodos: {nombre: Metodo}; bancos: lista de Banco; ref: Referencia por defecto (un banco puede traer la suya).
    Un método que falla en un banco (p. ej. Bisque sin células) queda en `errores` y no corta la comparación."""
    filas, ests, infos, errores = [], {}, {}, {}
    for banco in bancos:
        r = banco.referencia if banco.referencia is not None else ref
        if r is None:
            raise ValueError(f"el banco {banco.nombre} no tiene referencia y no se pasó `ref`")
        for nombre, metodo in metodos.items():
            t0 = time.time()
            try:
                est = metodo.estimar(r, banco.bulk)
            except Exception:
                errores[(banco.nombre, nombre)] = traceback.format_exc()
                if verbose:
                    print(f"  {banco.nombre} / {nombre}: ERROR ({traceback.format_exc().strip().splitlines()[-1]})")
                continue
            ests[(banco.nombre, nombre)] = est
            infos[(banco.nombre, nombre)] = dict(metodo.info_)
            for f in evaluar(est, metodo.info_, banco, r, tipos_error):
                filas.append({'banco': banco.nombre, 'clase': banco.clase, 'metodo': nombre, **f})
            if verbose:
                print(f"  {banco.nombre} / {nombre}: {time.time() - t0:.1f} s", flush=True)
    return Resultados(pd.DataFrame(filas), ests, infos, errores)
