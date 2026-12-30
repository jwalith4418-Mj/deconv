"""Bancos de prueba: un bulk más lo que se sabe de él. Cuatro clases, según qué verdad hay:

  verdad    composición conocida por muestra (pseudobulk, mezclas simuladas): RMSE, Pearson, error por tipo.
  esperado  grupo de tejido que debería dominar cada muestra (poblaciones sorteadas por FACS): fracción en lo esperado
            y si el primero es el esperado.
  pares     la misma muestra en dos condiciones que no deberían cambiar la composición (raíz entera vs.
            protoplastizada): cuánto cambia la estimación (idealmente ~0).
  orden     series de muestras con un orden conocido (secciones de la punta hacia arriba): Spearman entre una lectura
            de madurez y la posición.
"""

from dataclasses import dataclass, field

import pandas as pd


@dataclass
class Banco:
    nombre: str
    bulk: pd.DataFrame                    # genes × muestras
    clase: str                            # 'verdad' | 'esperado' | 'pares' | 'orden'
    verdad: pd.DataFrame | None = None    # tipos × muestras (fracción de ARN)
    esperado: dict | None = None          # muestra → lista de grupos
    pares: dict | None = None             # nombre → (muestras de la condición A, muestras de la condición B)
    orden: dict | None = None             # serie → [muestras en orden]
    referencia: object = None             # Referencia propia (p. ej. sin las muestras de prueba); si no, la de comparar
    verdad_madurez: pd.Series | None = None  # para 'orden' con madurez conocida (secciones simuladas)
    notas: str = ''
    extra: dict = field(default_factory=dict)

    def __post_init__(self):
        clases = ('verdad', 'esperado', 'pares', 'orden')
        if self.clase not in clases:
            raise ValueError(f"clase debe ser una de {clases}")
        falta = {'verdad': self.verdad, 'esperado': self.esperado, 'pares': self.pares, 'orden': self.orden}
        if falta[self.clase] is None:
            raise ValueError(f"un banco de clase '{self.clase}' necesita `{self.clase}`")

    def __repr__(self):
        return f"Banco({self.nombre!r}, {self.clase}, {self.bulk.shape[1]} muestras, {self.bulk.shape[0]:,} genes)"
