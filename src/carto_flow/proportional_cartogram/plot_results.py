"""Result dataclasses returned by visualization functions.

Each plot function returns one of these dataclasses, providing named access to
the underlying matplotlib artist objects alongside the axes, so users can
further style or query the rendered elements after plotting.

Examples
--------
>>> import geopandas as gpd
>>> from shapely.geometry import box
>>> gdf = gpd.GeoDataFrame(
...     {"population": [1, 3], "agriculture": [0.2, 0.5], "industry": [0.3, 0.4]},
...     geometry=[box(0, 0, 1, 1), box(1, 0, 2, 1)],
... )
>>> from carto_flow.proportional_cartogram import partition_geometries, plot_dot_density, plot_partitions
>>> result = partition_geometries(gdf, ['agriculture', 'industry'], method='split')
>>>
>>> pr = plot_partitions(result, facecolor="category")
>>> pr.partition_collections[0].set_alpha(0.5)
>>> pr.legend.set_title("Custom legend title")

>>> pr = plot_partitions(result, facecolor="area")
>>> pr.colorbar.set_label("Area (km²)")
>>> pr.complement_collections[0].set_edgecolor("red")

>>> dr = plot_dot_density(gdf, columns="population", n_dots=100)
>>> dr.dot_collections[0].set_sizes([6])
>>> dr.legend.set_title("Variable")
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import matplotlib.pyplot as plt
    from matplotlib.collections import Collection, PathCollection
    from matplotlib.colorbar import Colorbar
    from matplotlib.legend import Legend


@dataclass
class PartitionsPlotResult:
    """Artists produced by ``plot_partitions()``.

    Attributes
    ----------
    ax : plt.Axes
        The axes containing all artists.
    partition_collections : list[Collection]
        Geometry collections for non-complement partitions, in the order
        they were plotted (one collection per styling group — geometries
        sharing the same alpha, edgecolor, and linewidth are batched together).
    complement_collections : list[Collection]
        Geometry collections for complement (remainder) geometries, in the
        order they were plotted.  Empty when *include_complement* = ``False``
        or when no complement geometries exist.
    colorbar : Colorbar or None
        Colorbar for continuous coloring.  Present when *color_by* is not
        ``'category'`` and *legend* = ``True``.
    legend : Legend or None
        Patch legend for categorical coloring.  Present when *color_by* =
        ``'category'`` and *legend* = ``True``.
    projection : CRS or None
        The coordinate system of the axes.
    """

    ax: plt.Axes
    partition_collections: list[Collection]
    complement_collections: list[Collection] = field(default_factory=list)
    colorbar: Colorbar | None = None
    legend: Legend | None = None
    projection: Any = None


@dataclass
class DotDensityPlotResult:
    """Artists produced by ``plot_dot_density()``.

    Attributes
    ----------
    ax : plt.Axes
        The axes containing all artists.
    dot_collections : list[PathCollection]
        Scatter collections for dots, one per category, in the order categories
        were encountered in the ``dots_gdf``.
    base_collection : Collection or None
        The polygon patch collection for the background geometries.
        ``None`` when no base geometries were plotted.
    legend : Legend or None
        Categorical legend for dot colors. Present when *legend* = ``True``
        and at least one category exists.
    projection : CRS or None
        The coordinate system of the axes.
    """

    ax: plt.Axes
    dot_collections: list[PathCollection]
    base_collection: Collection | None = None
    legend: Legend | None = None
    projection: Any = None
