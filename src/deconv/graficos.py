"""Corte transversal esquemático de la raíz, con cada tejido coloreado por un valor.

Sirve para mostrar cualquier resultado por tipo celular sobre la anatomía: fracciones de deconvolución, respuesta a un
mutante, expresión de un gen. Las claves son las etiquetas del atlas de Arabidopsis (`celltype_fine` de integratedV2).

El dibujo es un esquema, no está a escala. Tiene, de afuera hacia adentro:
- cofia lateral (20 células, opcional);
- epidermis (16 células, alternando atricoblasto sobre cada célula de corteza y tricoblasto sobre cada unión);
- corteza y endodermis (8 células cada una);
- periciclo (12 células: 3 por polo de xilema son XPP y el resto PPP);
- estela con el eje de xilema horizontal (metaxilema al centro, protoxilema en los extremos), dos polos de floema
  (protofloema y células de floema) y procámbium rellenando.
Los tipos del ápice (columela, iniciales, meristema) no aparecen en un corte maduro y se ignoran.

    from deconv import graficos
    graficos.corte_raiz({"Cortex": 0.8, "Xylem Pole Pericycle": 0.6}, ausentes=["Endodermis"])
    graficos.paneles({"scr-4": dict_scr, "shr-2": dict_shr}, ausentes=["Endodermis"], etiqueta_barra="señal")
    graficos.desde_estimacion(est)          # est: tipos × muestras, el resultado de metodo.estimar(ref, bulk)

Necesita matplotlib: `pip install "deconv[graficos]"`.
"""

import warnings

import numpy as np

try:
    import matplotlib.pyplot as plt
    from matplotlib import colors as mcolors
    from matplotlib.cm import ScalarMappable
    from matplotlib.lines import Line2D
    from matplotlib.patches import Circle, Wedge
except ImportError as e:  # pragma: no cover
    raise ImportError('deconv.graficos necesita matplotlib: pip install "deconv[graficos]"') from e

__all__ = ['corte_raiz', 'paneles', 'desde_estimacion', 'IDENTIDAD', 'REGIONES']

# color de identidad por tejido
IDENTIDAD = {
    "Lateral Root Cap": "#e0a020",
    "Trichoblast": "#3d8fe0",
    "Atrichoblast": "#8fbff0",
    "Cortex": "#3fb47c",
    "Endodermis": "#e2468a",
    "Xylem Pole Pericycle": "#c27be0",
    "Phloem pole pericycle": "#9a8ae6",
    "Procambium": "#6a57c9",
    "Metaxylem": "#5d6b8f",
    "Protoxylem": "#8d9ab8",
    "Protophloem": "#b9a6ea",
    "Phloem": "#d8cdf3",
}

# región del dibujo → etiquetas del atlas que la pueden colorear, en orden de prioridad
REGIONES = {
    "Lateral Root Cap": ["Lateral Root Cap"],
    "Trichoblast": ["Trichoblast"],
    "Atrichoblast": ["Atrichoblast"],
    "Cortex": ["Cortex"],
    "Endodermis": ["Endodermis"],
    "Xylem Pole Pericycle": ["Xylem Pole Pericycle"],
    "Phloem pole pericycle": ["Phloem pole pericycle"],
    "Procambium": ["Procambium", "Stele (unassigned)"],
    "Metaxylem": ["Metaxylem", "Xylem"],
    "Protoxylem": ["Protoxylem", "Xylem"],
    "Protophloem": ["Protophloem", "Phloem"],
    "Phloem": ["Phloem", "Protophloem"],
}
NO_DIBUJABLES = {"Distal Columella", "Root Cap Initials", "Meristem", "Meristem (root cap)",
                 "Meristem (epidermis)", "LRC (dPCD)", "Stele (unassigned)", "Xylem"}

# radios (unidades arbitrarias; el corte mide ~320 de diámetro)
ANILLOS = [  # (región o función de índice, r_interno, r_externo, n_células, desfase en grados)
    ("Lateral Root Cap", 147, 159, 20, 0.0),
    ("epidermis", 125, 145, 16, 22.5),
    ("Cortex", 99, 123, 8, 22.5),
    ("Endodermis", 81, 97, 8, 22.5),
    ("pericycle", 66, 79, 12, 0.0),
]


def _celulas():
    """Lista de (región, patch sin color). Determinística: el procámbium usa una semilla fija."""
    out = []
    for nombre, r1, r2, n, off in ANILLOS:
        w = 360 / n
        for k in range(n):
            c = off + k * w
            if nombre == "epidermis":
                reg = "Trichoblast" if k % 2 else "Atrichoblast"
            elif nombre == "pericycle":
                d = min(abs((c + 180) % 360 - 180), abs((c - 180 + 180) % 360 - 180))
                reg = "Xylem Pole Pericycle" if d <= 31 else "Phloem pole pericycle"
            else:
                reg = nombre
            out.append((reg, Wedge((0, 0), r2 - 0.5, c - w / 2 + 0.8, c + w / 2 - 0.8, width=r2 - r1 - 1)))
    fijas = [(0, 0, 11, "Metaxylem"), (21, 0, 8.5, "Metaxylem"), (-21, 0, 8.5, "Metaxylem"),
             (39, 0, 6.5, "Protoxylem"), (-39, 0, 6.5, "Protoxylem"),
             (0, 41, 7, "Protophloem"), (0, -41, 7, "Protophloem"),
             (12, 44, 5, "Phloem"), (-12, 44, 5, "Phloem"), (12, -44, 5, "Phloem"), (-12, -44, 5, "Phloem")]
    puestas = [(x, y, r) for x, y, r, _ in fijas]
    out += [(reg, Circle((x, y), r)) for x, y, r, reg in fijas]
    rng = np.random.default_rng(7)
    for y in np.arange(-58, 59, 10.5):
        for x in np.arange(-58, 59, 10.5):
            px, py = x + rng.uniform(-1.75, 1.75), y + rng.uniform(-1.75, 1.75)
            r = 4.4 + rng.uniform(0, 1.1)
            if np.hypot(px, py) + r > 63:
                continue
            if any(np.hypot(px - qx, py - qy) < r + qr + 1.2 for qx, qy, qr in puestas):
                continue
            puestas.append((px, py, r))
            out.append(("Procambium", Circle((px, py), r)))
    return out


def _valor_region(region, valores):
    for etiqueta in REGIONES[region]:
        v = valores.get(etiqueta)
        if v is not None and np.isfinite(v):
            return float(v)
    return np.nan


def corte_raiz(valores=None, ax=None, *, cmap="magma_r", norm=None, vmin=None, vmax=None, ausentes=(),
               mostrar_cofia=True, color_nan="#dcdcdc", borde="white", lw=0.8, titulo=None,
               colorbar=True, etiqueta_barra="", leyenda=False):
    """Dibuja el corte en `ax`. Devuelve el ScalarMappable (o None en modo identidad).

    valores: dict {etiqueta del atlas: número} (o una Series). Si es None, colorea por identidad de tejido.
    ausentes: tejidos que no existen en la muestra (p. ej. "Endodermis" en scr/shr): se dibujan punteados y vacíos.
    Tejidos sin valor (o NaN) van en `color_nan`.
    norm: cualquier Normalize de matplotlib (p. ej. TwoSlopeNorm para log2FC). Si no, Normalize(vmin, vmax).
    """
    ax = ax or plt.gca()
    identidad = valores is None
    if not identidad:
        valores = dict(valores)
        sobra = set(valores) - set(IDENTIDAD) - NO_DIBUJABLES
        if sobra:
            warnings.warn(f"etiquetas sin región en el corte: {sorted(sobra)}")
        if norm is None:
            vs = [v for v in valores.values() if v is not None and np.isfinite(v)]
            norm = mcolors.Normalize(vmin if vmin is not None else min(vs), vmax if vmax is not None else max(vs))
        cm = plt.get_cmap(cmap)
    ausentes = set(ausentes)
    for region, patch in _celulas():
        if region == "Lateral Root Cap" and not mostrar_cofia:
            continue
        if region in ausentes:
            patch.set(facecolor="none", edgecolor="#9a9a9a", linestyle=(0, (2, 2)), linewidth=lw)
        else:
            if identidad:
                fc = IDENTIDAD[region]
            else:
                v = _valor_region(region, valores)
                fc = color_nan if np.isnan(v) else cm(norm(v))
            patch.set(facecolor=fc, edgecolor=borde, linewidth=lw)
        ax.add_patch(patch)
    lim = 162 if mostrar_cofia else 148
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.axis("off")
    if titulo:
        ax.set_title(titulo)
    if leyenda:
        regiones = [r for r in IDENTIDAD if mostrar_cofia or r != "Lateral Root Cap"]
        handles = [Line2D([], [], marker="s", ls="", ms=9, mfc=IDENTIDAD[r], mec="none", label=r) for r in regiones]
        ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False, fontsize=8)
    if identidad:
        return None
    sm = ScalarMappable(norm=norm, cmap=cm)
    if colorbar:
        ax.figure.colorbar(sm, ax=ax, shrink=0.7, label=etiqueta_barra)
    return sm


def paneles(valores_por_panel, *, ancho=3.6, etiqueta_barra="", norm=None, vmin=None, vmax=None, **kw):
    """Varios cortes lado a lado con una sola escala de color compartida. Devuelve la figura."""
    valores_por_panel = {k: dict(v) for k, v in valores_por_panel.items()}
    todos = [v for d in valores_por_panel.values() for v in d.values() if v is not None and np.isfinite(v)]
    norm = norm or mcolors.Normalize(vmin if vmin is not None else min(todos), vmax if vmax is not None else max(todos))
    n = len(valores_por_panel)
    fig, axs = plt.subplots(1, n, figsize=(ancho * n + 0.8, ancho), squeeze=False)
    sm = None
    for ax, (nombre, vals) in zip(axs[0], valores_por_panel.items()):
        sm = corte_raiz(vals, ax, norm=norm, colorbar=False, titulo=nombre, **kw)
    fig.colorbar(sm, ax=axs[0].tolist(), shrink=0.75, label=etiqueta_barra)
    return fig


def desde_estimacion(est, muestras=None, *, etiqueta_barra="fracción de ARN estimada", cmap="viridis", vmin=0,
                     **kw):
    """Un corte por muestra a partir del resultado de `metodo.estimar(ref, bulk)` (DataFrame tipos × muestras).

    muestras: columnas a dibujar (por defecto hasta las primeras 4). Todas comparten la escala de color.
    El resto de los argumentos (ausentes, mostrar_cofia, vmax, ...) pasan a `corte_raiz`. Devuelve la figura.
    """
    muestras = list(est.columns[:4]) if muestras is None else list(muestras)
    return paneles({m: est[m].to_dict() for m in muestras}, etiqueta_barra=etiqueta_barra, cmap=cmap, vmin=vmin, **kw)
