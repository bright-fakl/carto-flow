# ruff: noqa: RUF002
"""Visualization functions for symbol cartograms."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from .._plot_params import classify_string, deprecated_params, deprecated_to_dict
from ..style import resolve_style, styled
from .result import SymbolCartogram

if TYPE_CHECKING:
    import geopandas as gpd
    import matplotlib.pyplot as plt
    from matplotlib.collections import PatchCollection
    from matplotlib.colorbar import Colorbar
    from matplotlib.colors import Normalize
    from matplotlib.legend import Legend
    from numpy.typing import NDArray

    from .layouts import LayoutResult
    from .plot_results import (
        AdjacencyHeatmapResult,
        AdjacencyPlotResult,
        ComparisonPlotResult,
        DisplacementPlotResult,
        SymbolsPlotResult,
        TilingPlotResult,
    )

# Default hatch patterns cycled when auto-assigning hatches to categories.
_HATCH_DEFAULTS: list[str] = ["/", "\\", ".", "x", "o", "+", "-", "|", "*", "O"]


@deprecated_params(facecolor="column")
@styled
def plot_comparison(
    original_gdf: gpd.GeoDataFrame,
    result: SymbolCartogram,
    facecolor: Any = None,
    figsize: tuple[float, float] = (14, 6),
    **kwargs: Any,
) -> ComparisonPlotResult:
    """Side-by-side comparison of original geometries and symbols.

    Parameters
    ----------
    original_gdf : gpd.GeoDataFrame
        Original GeoDataFrame.
    result : SymbolCartogram
        Symbol cartogram result.
    facecolor : str, array-like, optional
        Fill of the symbols and, when it is a column or a color, of the original geometries.
        Resolved as in :meth:`SymbolCartogram.plot`.
    figsize : tuple
        Figure size.
    **kwargs
        Passed to :meth:`SymbolCartogram.plot`. The original geometries take ``cmap``, ``center``, ``categorical``,
        ``norm``, ``vmin``, ``vmax``, ``alpha``, a numeric ``linewidth`` and a color ``edgecolor``.

    Returns
    -------
    ComparisonPlotResult
        Result with figure, axes, and captured artists.

    """
    import matplotlib.pyplot as plt

    from .plot_results import ComparisonPlotResult

    geometry = original_gdf.geometry
    if len(geometry) and (geometry.isna() | geometry.is_empty).all():
        raise ValueError(f"original_gdf holds no shapes. {_NO_OUTLINES}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

    # Plot original — capture collections added by geopandas
    import pandas as pd

    from .._fill import Fill, plot_fill

    st = resolve_style()
    st.apply_axes(ax1)
    before = len(ax1.collections)
    fill = Fill({})
    if isinstance(facecolor, str):
        try:
            kind = classify_string(facecolor, original_gdf.columns, stacklevel=3)
        except ValueError:
            kind = None  # a column of the symbols only: the original geometries stay uncolored
        if kind == "column":
            values = original_gdf[facecolor]
            numeric = pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values)
            categorical = kwargs.get("categorical")
            if categorical is True or (categorical is None and not numeric):
                role = "categorical"
            elif kwargs.get("center") is not None:
                role = "diverging"
            else:
                role = "sequential"
            fill = Fill({"column": facecolor}, role, facecolor, facecolor)
        elif kind == "color":
            fill = Fill({"facecolor": facecolor})
    shared = {k: v for k, v in kwargs.items() if k in ("vmin", "vmax", "alpha") and isinstance(v, (int, float))}
    if isinstance(kwargs.get("linewidth"), (int, float)):
        shared["linewidth"] = kwargs["linewidth"]
    if isinstance(kwargs.get("edgecolor"), str) and _is_mpl_color(kwargs["edgecolor"]):
        shared["edgecolor"] = kwargs["edgecolor"]
    plot_fill(
        ax1,
        original_gdf,
        fill,
        st,
        cmap=kwargs.get("cmap"),
        default_cmap=None,
        norm=kwargs.get("norm"),
        center=kwargs.get("center"),
        legend=True,
        legend_kwargs=None,
        legend_label=None,
        categorical=kwargs.get("categorical"),
        kwargs=shared,
    )
    original_collections = list(ax1.collections[before:])
    ax1.set_aspect("equal")
    ax1.set_axis_off()
    ax1.set_title("Original")

    # Plot symbols
    symbols_result = result.plot(ax=ax2, facecolor=facecolor, **kwargs)
    ax2.set_title(f"Symbol Cartogram ({result.status.value})")

    plt.tight_layout()
    return ComparisonPlotResult(
        fig=fig,
        ax_original=ax1,
        ax_cartogram=ax2,
        symbols=symbols_result,
        original_collections=original_collections,
    )


# Said where a plot needs the input and the cartogram holds none of it.
_NO_OUTLINES = (
    "A tilegram without reference outlines holds no shapes or positions of the regions. Use a tilegram with "
    "'references', or apply the tilegram with apply_tilegram() to a cartogram of the input."
)


def _require_positions(xy: NDArray) -> None:
    """Raise if there are points, and none of them is a position."""
    if len(xy) and not np.isfinite(xy).all(axis=1).any():
        raise ValueError(f"No original positions available. {_NO_OUTLINES}")


def _centroids(geometries: Any) -> NDArray:
    """Centroid of each geometry, shape ``(n, 2)``; NaN where there is none."""
    import shapely

    centers = shapely.centroid(np.asarray(geometries.values, dtype=object))
    return np.column_stack([shapely.get_x(centers), shapely.get_y(centers)])


# Largest step (degrees) of a link before it is projected, and the distance kept from the edge of the map.
_LINK_STEP = 0.5
_OFF_SEAM = 1e-7


def _view_positions(xy: NDArray, crs: Any, view: Any, sphere: bool) -> NDArray:
    """Points in the coordinates of the symbols, in those of the axes; NaN where the projection has no position."""
    import shapely

    from ..geo_utils.view import view_geometries

    if view is None:
        return xy
    if view != crs:
        xy = np.asarray(xy, dtype=float)
        known = np.isfinite(xy).all(axis=1)  # a region without an outline has no position to convert
        converted = np.full_like(xy, np.nan)
        if known.any():
            converted[known] = shapely.get_coordinates(view_geometries(shapely.points(xy[known]), crs, view))
        xy = converted
    xy = np.where(np.isfinite(xy).all(axis=1)[:, None], xy, np.nan)
    if sphere and view.is_geographic:  # as the symbols, which are cut at longitude 180
        xy = np.column_stack([(xy[:, 0] + 180.0) % 360.0 - 180.0, xy[:, 1]])
    if len(xy) and np.isnan(xy).all():
        raise ValueError("No position to draw in the requested projection.")
    return xy


def _central_meridian(view: Any) -> float:
    """The longitude in the middle of a map in *view*; the map is cut half a turn from it."""
    with warnings.catch_warnings():  # the PROJ form of a CRS does not hold all of it
        warnings.simplefilter("ignore", UserWarning)
        return float(view.to_dict().get("lon_0", 0.0))


def _view_segments(segments: list, crs: Any, view: Any, sphere: bool) -> list:
    """Straight links in the coordinates of the symbols, as lines in the coordinates of the axes.

    A link becomes a curve, and is cut where it crosses the edge of the map; the parts are separated by a row of NaN.
    """
    import shapely

    from ..flow_cartogram.sphere_landmarks import _split_line
    from ..geo_utils.view import view_geometries

    if not segments or view is None or (view == crs and not sphere):
        return segments
    # a link to a region without a position has no line
    known = [bool(np.isfinite(segment).all()) for segment in segments]
    if not all(known):
        drawn_links = iter(_view_segments([x for x, k in zip(segments, known, strict=True) if k], crs, view, sphere))
        return [next(drawn_links) if k else np.full((2, 2), np.nan) for k in known]
    geographic = crs.geodetic_crs
    lines = view_geometries(shapely.linestrings(np.asarray(segments)), crs, geographic)
    middle = _central_meridian(view)
    out = []
    for line in lines:
        xy = shapely.get_coordinates(line).copy()
        xy[:, 0] = np.unwrap(xy[:, 0], period=360.0) - middle
        xy[:, 0] -= 360.0 * np.round(xy[0, 0] / 360.0)
        parts = shapely.get_parts(_split_line(shapely.segmentize(shapely.LineString(xy), _LINK_STEP)))
        drawn: list = []
        for part in parts:
            vertices = shapely.get_coordinates(part)
            vertices[:, 0] = np.clip(vertices[:, 0], _OFF_SEAM - 180.0, 180.0 - _OFF_SEAM) + middle
            points = view_geometries(shapely.points(vertices), geographic, view)
            vertices = shapely.get_coordinates(points)
            vertices[~np.isfinite(vertices).all(axis=1)] = np.nan
            drawn += [vertices, np.full((1, 2), np.nan)]
        out.append(np.vstack(drawn[:-1]))
    return out


def _view_arrows(
    result: SymbolCartogram, origins: NDArray, displacements: NDArray, view: Any
) -> tuple[NDArray, NDArray]:
    """Start points and vectors of the displacement arrows in the coordinates of the axes."""
    import shapely

    from ..geo_utils.view import view_geometries

    crs = result.symbols.crs
    sphere = result.layout_result is not None and result.layout_result.projection == "sphere"
    if view is None or (view == crs and not sphere):
        return origins, displacements
    ends = origins + displacements
    start = _view_positions(origins, crs, view, sphere)
    end = _view_positions(ends, crs, view, sphere)
    if sphere:
        # an arrow across the edge of the map leaves it, and does not run across the whole map
        middle = _central_meridian(view)
        turns = (origins[:, 0] - middle + 180.0) % 360.0 - 180.0 + displacements[:, 0]
        turns = np.where(turns > 180.0, 1, np.where(turns < -180.0, -1, 0))
        crossing = np.flatnonzero(turns)
        if len(crossing):
            east, west = (
                shapely.get_coordinates(
                    view_geometries(
                        shapely.points(np.full(len(crossing), middle + side), ends[crossing, 1]),
                        crs.geodetic_crs,
                        view,
                    )
                )
                for side in (180.0 - _OFF_SEAM, _OFF_SEAM - 180.0)
            )
            end[crossing] += turns[crossing, None] * (east - west)
    return start, end - start


def _view_outlines(gdf: gpd.GeoDataFrame, view: Any) -> gpd.GeoDataFrame:
    """*gdf* in the coordinates of the axes, converted as ``plot()`` converts ``source_gdf``."""
    import shapely

    from ..geo_utils.view import view_frame

    shown = view_frame(gdf, view)
    if shown is gdf:
        return gdf
    # a geometry behind the horizon of an azimuthal projection has no position
    return shown[np.isfinite(shapely.bounds(np.asarray(shown.geometry.values))).all(axis=1)]


@deprecated_to_dict("arrows_kwargs", arrow_color="color", arrow_alpha="alpha")
@styled
def plot_displacement(
    result: SymbolCartogram,
    ax: plt.Axes | None = None,
    arrow_scale: float = 1.0,
    arrows_kwargs: dict | None = None,
    show_symbols: bool = True,
    **kwargs: Any,
) -> DisplacementPlotResult:
    """Plot displacement arrows from original centroids to symbol centers.

    Parameters
    ----------
    result : SymbolCartogram
        Symbol cartogram result.
    ax : plt.Axes, optional
        Axes to plot on.
    arrow_scale : float
        Scale factor for arrow width.
    arrows_kwargs : dict, optional
        Keyword arguments of ``Axes.quiver`` for the arrows, for example ``{"color": "red", "alpha": 0.7}``
        (the defaults).
    show_symbols : bool
        Whether to show symbols underneath arrows.
    **kwargs
        Passed to result.plot() if show_symbols=True. ``projection``, as in :meth:`SymbolCartogram.plot`, applies to
        the arrows and the symbols, also with ``show_symbols=False``.

    Returns
    -------
    DisplacementPlotResult
        Result with the axes and captured artists.

    Raises
    ------
    ValueError
        If there are no original positions, or none has a position in the projection.

    """
    import matplotlib.pyplot as plt

    from .plot_results import DisplacementPlotResult

    view = result._view_target(kwargs.get("projection", "auto"))

    # Get displacement vectors
    displacements = result.get_displacement_vectors()

    # Get original positions
    if result.layout_result is not None:
        origins = result.layout_result.positions
        if result.layout_result.source_indices is not None:
            origins = origins[result.layout_result.source_indices]
    elif result._source_gdf is not None:
        source_geoms = result._source_gdf.geometry
        if result._valid_mask is not None:
            source_geoms = source_geoms.loc[result._valid_mask]
        origins = _centroids(source_geoms)
    else:
        raise ValueError("No original positions available for displacement plot")
    _require_positions(origins)

    if ax is None:
        _, ax = plt.subplots(1, 1, figsize=(10, 8))

    symbols_result = None
    if show_symbols:
        symbols_result = result.plot(ax=ax, **kwargs)

    origins, displacements = _view_arrows(result, origins, displacements, view)

    # Plot arrows
    quiver_artist = ax.quiver(
        origins[:, 0],
        origins[:, 1],
        displacements[:, 0],
        displacements[:, 1],
        angles="xy",
        scale_units="xy",
        scale=1,
        **{
            "color": resolve_style().pick("accent_color", "red"),
            "alpha": 0.7,
            "width": 0.003 * arrow_scale,
            **(arrows_kwargs or {}),
        },
    )

    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.set_title("Displacement Vectors")

    return DisplacementPlotResult(ax=ax, arrows=quiver_artist, symbols=symbols_result)


@deprecated_params(
    link_color="edge_color",
    link_cmap="edge_cmap",
    link_alpha="edge_alpha",
    link_linewidth="edge_width",
    node_markersize="node_size",
    link_legend="colorbar",
    link_legend_kwargs="colorbar_kwds",
)
@styled
def plot_adjacency(
    result: SymbolCartogram,
    original_gdf: gpd.GeoDataFrame | None = None,
    adjacency: NDArray | None = None,
    ax: plt.Axes | None = None,
    link_color: str | None = None,
    link_cmap: Any = None,
    link_alpha: float = 0.6,
    link_linewidth: float = 1.5,
    node_markersize: float = 20,
    show_symbols: bool = True,
    show_original: bool = False,
    use_original_positions: bool = False,
    link_legend: bool = True,
    link_legend_kwargs: dict | None = None,
    **kwargs: Any,
) -> AdjacencyPlotResult:
    """Visualize the adjacency graph overlaid on the cartogram.

    Draws edges between adjacent symbol centers. Edge color can be fixed
    or mapped to adjacency weight via a colormap.

    Parameters
    ----------
    result : SymbolCartogram
        Symbol cartogram result.
    original_gdf : gpd.GeoDataFrame, optional
        Original GeoDataFrame for underlay when ``show_original=True``.
        Also used as the node position source when
        ``use_original_positions=True``.
    adjacency : np.ndarray, optional
        Adjacency matrix of shape ``(n, n)``. If None, uses the matrix
        stored in the result (``result.layout_result.adjacency``).
    ax : plt.Axes, optional
        Axes to plot on. Created if not provided.
    link_color : str, optional
        Fixed color for all edges. If None, edges are colored by weight
        using ``link_cmap``.
    link_cmap : str or Colormap, optional
        Colormap for edge weights (used when ``link_color`` is None). Default: the sequential colormap of the
        style, else ``"viridis"``.
    link_alpha : float
        Edge transparency.
    link_linewidth : float
        Base edge line width.
    node_markersize : float
        Size of node markers at symbol centers.
    show_symbols : bool
        Whether to show symbol polygons underneath.
    show_original : bool
        Whether to show original geometry boundaries.
    use_original_positions : bool
        When ``True``, draw graph nodes at the centroids of the original
        geometries instead of the cartogram symbol centers.  Position
        lookup order: ``original_gdf`` (if provided) →
        ``result.layout_result.positions`` → ``result._source_gdf``.
        Raises ``ValueError`` when no original positions can be found.
        Default ``False``.
    link_legend : bool
        Whether to attach a link_legend for edge weights when ``link_color``
        is ``None`` (i.e. edges are colored by weight via ``link_cmap``).
        The link_legend range is fixed to ``[0, 1]`` (the valid range for all
        adjacency modes) so it is comparable across datasets.  Default ``True``.
    link_legend_kwargs : dict, optional
        Keyword arguments forwarded to ``Figure.colorbar()``.  Common keys:
        ``shrink``, ``label``, ``orientation``, ``pad``.  Defaults to
        ``{"shrink": 0.6, "label": "adjacency weight"}``.
    **kwargs
        Passed to ``result.plot()`` if ``show_symbols=True``. ``projection``, as in :meth:`SymbolCartogram.plot`,
        applies to the symbols, links, nodes and original geometries, also with ``show_symbols=False``.

    Returns
    -------
    AdjacencyPlotResult
        Result with the axes and captured artists. A link that the projection cuts, as at longitude 180, has its
        parts in one segment, separated by a row of NaN.

    Raises
    ------
    ValueError
        If there is no adjacency matrix or no original position, or no node has a position in the projection.

    """
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.colors import Normalize

    from ..geo_utils.view import view_frame
    from .plot_results import AdjacencyPlotResult

    st = resolve_style()
    if link_cmap is None:
        link_cmap = st.colormap("sequential") or "viridis"

    # Resolve adjacency matrix
    adj = (
        adjacency
        if adjacency is not None
        else (result.layout_result.adjacency if result.layout_result is not None else None)
    )
    if adj is None:
        raise ValueError(
            "No adjacency matrix available. Pass one explicitly or ensure "
            "the result was created with adjacency computation.",
        )

    sphere = result.layout_result is not None and result.layout_result.projection == "sphere"
    crs = result.symbols.crs
    view = result._view_target(kwargs.get("projection", "auto"))

    # Get node positions
    if use_original_positions:
        # on the sphere the layout holds the middle of every region
        if original_gdf is not None and not sphere:
            centers = _centroids(view_frame(original_gdf, crs).geometry)
        elif result.layout_result is not None:
            centers = result.layout_result.positions
        elif result._source_gdf is not None:
            source_geoms = view_frame(result._source_gdf, crs).geometry
            if result._valid_mask is not None:
                source_geoms = source_geoms.loc[result._valid_mask]
            centers = _centroids(source_geoms)
        else:
            raise ValueError(
                "No original positions available. Pass original_gdf or ensure the "
                "result was created from a GeoDataFrame."
            )
        _require_positions(centers)
    else:
        all_pos = np.column_stack([
            result.symbols["_symbol_x"].values,
            result.symbols["_symbol_y"].values,
        ])
        src_idx = result.layout_result.source_indices if result.layout_result is not None else None
        if src_idx is not None:
            if sphere:  # the symbols of a region may lie on both sides of longitude 180
                first = all_pos[np.unique(src_idx, return_index=True)[1], 0]
                reference = np.zeros(adj.shape[0])
                reference[np.unique(src_idx)] = first
                all_pos[:, 0] = reference[src_idx] + (all_pos[:, 0] - reference[src_idx] + 180.0) % 360.0 - 180.0
            G = adj.shape[0]
            geom_centers = np.zeros((G, 2))
            np.add.at(geom_centers, src_idx, all_pos)
            cnts = np.bincount(src_idx, minlength=G).clip(min=1)
            centers = geom_centers / cnts[:, None]
        else:
            centers = all_pos
    n = len(centers)

    if ax is None:
        _, ax = plt.subplots(1, 1, figsize=(10, 8))

    # Show underlay — capture original geometry collections
    original_collections: list = []
    if show_original and original_gdf is not None:
        before = len(ax.collections)
        _view_outlines(original_gdf, view).plot(
            ax=ax, facecolor="none", edgecolor=st.rc.get("axes.edgecolor", "lightgray"), linewidth=0.5
        )
        original_collections = list(ax.collections[before:])

    symbols_result = None
    if show_symbols:
        symbols_result = result.plot(ax=ax, **kwargs)

    # Collect edges
    segments = []
    weights = []
    edge_pairs: list[tuple[int, int]] = []
    for i in range(n):
        for j in range(i + 1, n):
            w = max(adj[i, j], adj[j, i])  # handle asymmetric matrices
            if w > 0:
                end = centers[j]
                if sphere:  # the short way around the earth
                    end = np.array([centers[i][0] + (end[0] - centers[i][0] + 180.0) % 360.0 - 180.0, end[1]])
                segments.append([centers[i], end])
                weights.append(w)
                edge_pairs.append((i, j))

    segments = _view_segments(segments, crs, view, sphere)
    centers = _view_positions(centers, crs, view, sphere)

    edge_collection = None
    colorbar_art = None
    if segments:
        weights_arr = np.array(weights)

        if link_color is not None:
            lc = LineCollection(
                segments,
                colors=link_color,
                alpha=link_alpha,
                linewidths=link_linewidth,
            )
        else:
            # All adjacency weights are in [0, 1]; fix the norm to that range
            # so the link_legend is comparable across datasets and modes.
            norm = Normalize(vmin=0.0, vmax=1.0)
            cmap_obj = plt.get_cmap(link_cmap)
            colors = cmap_obj(norm(weights_arr))
            lc = LineCollection(
                segments,
                colors=colors,
                alpha=link_alpha,
                linewidths=link_linewidth,
            )
            if link_legend:
                _cb_kwds = {"shrink": 0.6, "label": "adjacency weight", **(link_legend_kwargs or {})}
                if (_fig := ax.get_figure()) is not None:
                    cb_ax = _cb_kwds.pop("ax", ax)
                    colorbar_art = st.add_colorbar(_fig, cb_ax, cmap_obj, norm, _cb_kwds.pop("label"), **_cb_kwds)
        ax.add_collection(lc)
        edge_collection = lc

    # Plot nodes
    node_collection = None
    if node_markersize > 0:
        node_collection = ax.scatter(
            centers[:, 0],
            centers[:, 1],
            s=node_markersize,
            c=st.channel_value("stroke", "black"),
            zorder=5,
        )

    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.set_title("Adjacency Graph")

    return AdjacencyPlotResult(
        ax=ax,
        edges=edge_collection,
        edge_pairs=edge_pairs,
        nodes=node_collection,
        colorbar=colorbar_art,
        original_collections=original_collections,
        symbols=symbols_result,
    )


@deprecated_params(legend="colorbar", legend_kwargs="colorbar_kwds", tick_labelsize="tick_fontsize")
@styled
def plot_adjacency_heatmap(
    source: SymbolCartogram | LayoutResult | NDArray,
    labels: str | Sequence | None = None,
    sort_by: str | Sequence | None = None,
    *,
    ax: plt.Axes | None = None,
    figsize: tuple[float, float] | None = None,
    cmap: Any = None,
    vmin: float | None = None,
    vmax: float | None = None,
    show_values: bool = False,
    value_fmt: str = ".2g",
    legend: bool = True,
    legend_kwargs: dict | None = None,
    title: str | None = "Adjacency Matrix",
    source_gdf: gpd.GeoDataFrame | None = None,
    tick_labelsize: float | None = None,
) -> AdjacencyHeatmapResult:
    """Render the adjacency matrix as a heatmap for weight and structure inspection.

    Parameters
    ----------
    source : SymbolCartogram, LayoutResult, or ndarray
        Input containing the adjacency matrix.  Accepts:

        * ``SymbolCartogram`` – adjacency taken from
          ``source.layout_result.adjacency``.
        * ``LayoutResult`` – adjacency taken from ``source.adjacency``.
        * ``numpy.ndarray`` of shape ``(n, n)`` – used directly.
    labels : str, sequence of str, or None
        Row/column tick labels.

        * ``None`` (default) – integer indices ``0 … n-1``.
        * Column name string – looked up via internal column resolver; requires
          *source* to be a ``SymbolCartogram``.
        * Sequence of strings of length *n* – used directly.
    sort_by : None, str, or sequence
        Reorder rows and columns before plotting.

        * ``None`` (default) – original order.
        * ``"label"`` – alphabetical sort by resolved label strings.
        * Other column name string – ascending sort by that column's values;
          requires *source* to be a ``SymbolCartogram``.
        * Sequence of strings – one sort value per region; regions are sorted
          alphabetically ascending by these values
          (e.g. ``["high", "low", "medium", "high"]``).
        * Sequence of ints – explicit permutation of row/column indices.
    ax : plt.Axes, optional
        Axes to draw on.  Created when not provided.
    figsize : tuple, optional
        Figure size when creating a new figure.  Defaults to an auto-scaled
        value based on *n* (capped between 4 and 16 inches per side).
    cmap : str or Colormap, optional
        Colormap.  Default: the sequential colormap of the style, else ``"YlOrRd"``.
    vmin, vmax : float, optional
        Colormap data limits.  Defaults to the observed min/max of the matrix.
    show_values : bool
        Annotate non-zero cells with their formatted value.  Default ``False``.
    value_fmt : str
        Python format spec for cell annotations (e.g. ``".2g"``, ``"d"``).
        Default ``".2g"``.
    legend : bool
        Attach a legend to the axes.  Default ``True``.
    legend_kwargs : dict, optional
        Keyword arguments forwarded to ``Figure.colorbar()``.  Common keys:
        ``shrink``, ``label``, ``orientation``, ``pad``.  Defaults to
        ``{"shrink": 0.8, "label": "weight"}``.
    title : str or None
        Axes title.  Default ``"Adjacency Matrix"``.
    source_gdf : gpd.GeoDataFrame, optional
        External GeoDataFrame for column lookups when *labels* or *sort_by*
        is a column name string.
    tick_labelsize : float, optional
        Font size for the row and column tick labels.  When not provided,
        the size is auto-scaled based on *n* (between 5 and 9 pt).

    Returns
    -------
    AdjacencyHeatmapResult
        Result with the axes and captured artists.

    Raises
    ------
    ValueError
        If the adjacency matrix cannot be resolved, if *labels*/*sort_by*
        are column name strings but *source* is not a ``SymbolCartogram``,
        or if sequence lengths do not match *n*.

    Examples
    --------
    >>> # Basic usage with a SymbolCartogram
    >>> _ = plot_adjacency_heatmap(result)

    >>> # Label rows/columns from a data column, sorted alphabetically
    >>> _ = plot_adjacency_heatmap(result, labels="name", sort_by="label")

    >>> # Annotate non-zero cells
    >>> _ = plot_adjacency_heatmap(result, show_values=True, value_fmt=".0f")

    >>> # Pass a LayoutResult directly
    >>> _ = plot_adjacency_heatmap(result.layout_result)

    >>> # Pass a raw matrix with explicit labels
    >>> import numpy as np
    >>> _ = plot_adjacency_heatmap(np.eye(5) * 2, labels=list("ABCDE"))

    >>> # Sort by a numeric data column
    >>> _ = plot_adjacency_heatmap(result, labels="name", sort_by="population")

    >>> # Sort by string category values (alphabetical ascending)
    >>> _ = plot_adjacency_heatmap(result, labels="name",
    ...     sort_by=list(gdf["category"]))

    >>> # Override tick font size
    >>> _ = plot_adjacency_heatmap(result, labels="name", tick_labelsize=11)

    """
    import matplotlib.colors as mc
    import matplotlib.pyplot as plt

    from .plot_results import AdjacencyHeatmapResult

    st = resolve_style()
    if cmap is None:
        cmap = st.colormap("sequential") or "YlOrRd"

    # ------------------------------------------------------------------
    # A. Duck-type source and extract adjacency matrix
    # ------------------------------------------------------------------
    _result_for_labels: SymbolCartogram | None = None

    if isinstance(source, np.ndarray):
        adj = source.astype(float)
    elif isinstance(source, SymbolCartogram):
        # SymbolCartogram: has .symbols (GeoDataFrame) and .layout_result
        if source.layout_result is None:
            raise ValueError(
                "No adjacency matrix available: source.layout_result is None. "
                "Ensure the cartogram was created with adjacency computation."
            )
        adj = np.asarray(source.layout_result.adjacency, dtype=float)
        _result_for_labels = source
    else:
        # LayoutResult duck: has .adjacency, no .symbols
        adj = np.asarray(source.adjacency, dtype=float)

    n = adj.shape[0]
    if adj.ndim != 2 or adj.shape[1] != n:
        raise ValueError(f"Adjacency must be a square 2-D array, got shape {adj.shape}.")

    # ------------------------------------------------------------------
    # B. Resolve tick labels
    # ------------------------------------------------------------------
    tick_labels: list[str] = [str(i) for i in range(n)]

    if labels is not None:
        if isinstance(labels, str):
            if _result_for_labels is None:
                raise ValueError("labels as a column name string is only supported when source is a SymbolCartogram.")
            col_vals = _find_column(labels, _result_for_labels, source_gdf)
            tick_labels = [str(v) for v in col_vals]
        else:
            tick_labels = [str(v) for v in labels]
            if len(tick_labels) != n:
                raise ValueError(f"labels length {len(tick_labels)} does not match matrix size {n}.")

    # ------------------------------------------------------------------
    # C. Resolve sort_by into a permutation
    # ------------------------------------------------------------------
    perm: NDArray[np.intp] = np.arange(n)

    if sort_by is None:
        pass
    elif isinstance(sort_by, str) and sort_by == "label":
        perm = np.array(sorted(range(n), key=lambda i: tick_labels[i]), dtype=np.intp)
    elif isinstance(sort_by, str):
        if _result_for_labels is None:
            raise ValueError("sort_by as a column name is only supported when source is a SymbolCartogram.")
        sort_vals = _find_column(sort_by, _result_for_labels, source_gdf)
        perm = np.argsort(sort_vals, kind="stable").astype(np.intp)
    else:
        seq = list(sort_by)
        if len(seq) != n:
            raise ValueError(f"sort_by sequence length {len(seq)} does not match matrix size {n}.")
        if seq and isinstance(seq[0], str):
            # Sequence of string sort values → sort regions alphabetically by these values
            perm = np.argsort(seq, kind="stable").astype(np.intp)
        else:
            perm = np.asarray(seq, dtype=np.intp)
        if len(set(perm.tolist())) != n:
            raise ValueError("sort_by sequence contains duplicate entries.")

    # ------------------------------------------------------------------
    # D. Apply permutation to matrix and labels
    # ------------------------------------------------------------------
    adj_sorted = adj[np.ix_(perm, perm)]
    sorted_labels = [tick_labels[i] for i in perm]

    # ------------------------------------------------------------------
    # E. Create axes (auto-scale figsize based on n)
    # ------------------------------------------------------------------
    if ax is None:
        if figsize is None:
            side = max(4.0, min(0.4 * n + 2.0, 16.0))
            figsize = (side + 1.5, side)  # extra width for legend
        _, ax = plt.subplots(figsize=figsize)

    # ------------------------------------------------------------------
    # F. vmin / vmax with all-zeros guard
    # ------------------------------------------------------------------
    _vmin = vmin if vmin is not None else float(adj_sorted.min())
    _vmax = vmax if vmax is not None else float(adj_sorted.max())
    if _vmin == _vmax:
        _vmax = _vmin + 1.0

    # ------------------------------------------------------------------
    # G. Draw the image
    # ------------------------------------------------------------------
    im = ax.imshow(
        adj_sorted,
        cmap=cmap,
        vmin=_vmin,
        vmax=_vmax,
        aspect="equal",
        interpolation="nearest",
    )

    # ------------------------------------------------------------------
    # H. Tick labels (font size scales down for large n, or uses override)
    # ------------------------------------------------------------------
    fs = float(tick_labelsize) if tick_labelsize is not None else max(5.0, min(9.0, 10.0 - 0.15 * n))
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    if n > 6:
        ax.set_xticklabels(sorted_labels, rotation=45, ha="right", rotation_mode="anchor", fontsize=fs)
    else:
        ax.set_xticklabels(sorted_labels, rotation=0, ha="center", fontsize=fs)
    ax.set_yticklabels(sorted_labels, fontsize=fs)

    # ------------------------------------------------------------------
    # I. Optional cell value annotations (non-zero only to avoid clutter)
    # ------------------------------------------------------------------
    annotation_artists: list = []
    if show_values:
        cmap_obj = plt.get_cmap(cmap)
        norm_obj = mc.Normalize(vmin=_vmin, vmax=_vmax)
        ann_fs = max(4.0, fs - 1.0)
        for row in range(n):
            for col in range(n):
                val = float(adj_sorted[row, col])
                if val == 0:
                    continue
                rgba = cmap_obj(norm_obj(val))
                lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
                t = ax.text(
                    col,
                    row,
                    format(val, value_fmt),
                    ha="center",
                    va="center",
                    fontsize=ann_fs,
                    color="white" if lum < 0.45 else "black",
                )
                annotation_artists.append(t)

    # ------------------------------------------------------------------
    # J. Optional legend
    # ------------------------------------------------------------------
    colorbar_art = None
    if legend:
        _cb_kwds = {"shrink": 0.8, "label": "weight", **(legend_kwargs or {})}
        if (_fig := ax.get_figure()) is not None:
            cb_ax = _cb_kwds.pop("ax", ax)
            colorbar_art = st.add_colorbar(_fig, cb_ax, im.cmap, im.norm, _cb_kwds.pop("label"), **_cb_kwds)

    # ------------------------------------------------------------------
    # K. Title and return
    # ------------------------------------------------------------------
    if title is not None:
        ax.set_title(title)

    return AdjacencyHeatmapResult(
        ax=ax,
        image=im,
        annotations=annotation_artists,
        colorbar=colorbar_art,
    )


@deprecated_params(assigned_facecolor="assigned_color", unassigned_facecolor="unassigned_color")
@styled
def plot_tiling(
    result: SymbolCartogram,
    ax: plt.Axes | None = None,
    show_symbols: bool = True,
    show_assigned: bool = True,
    show_unassigned: bool = True,
    assigned_facecolor: str | None = None,
    unassigned_facecolor: str | None = None,
    tile_edgecolor: str | None = None,
    tile_linewidth: float | None = None,
    tile_alpha: float | None = None,
    **kwargs: Any,
) -> TilingPlotResult:
    """Visualize the tiling grid underlying a tile cartogram.

    Plots all tile polygons, distinguishing assigned tiles (with a region)
    from unassigned tiles (empty). Optionally overlays the symbol geometries.

    Parameters
    ----------
    result : SymbolCartogram
        Symbol cartogram result from the tiles layout.
    ax : plt.Axes, optional
        Axes to plot on. Created if not provided.
    show_symbols : bool
        Whether to overlay symbol geometries. Default True.
    show_assigned : bool
        Whether to show tiles that have a region assigned. Default True.
    show_unassigned : bool
        Whether to show unassigned (empty) tiles. Default True.
    assigned_facecolor : str, optional
        Fill color for tiles that have a region assigned. Default: the fill value of the style, else the reference fill moved toward the text color, else ``"#d4e6f1"``.
    unassigned_facecolor : str, optional
        Fill color for unassigned (empty) tiles. Default: the reference fill of the style, else ``"#f5f5f5"``.
    tile_edgecolor : str, optional
        Edge color for tile outlines. Default: the reference edge of the style, else ``"#999999"``.
    tile_linewidth : float, optional
        Line width for tile outlines. Default: the reference line width of the style, else 0.5.
    tile_alpha : float, optional
        Fill transparency for tiles. Default: the reference alpha of the style, else 0.5.
    **kwargs
        Passed to ``result.plot()`` if ``show_symbols=True``.
        For a layout on the sphere (``projection="sphere"``) the tiles are those of the grid of the whole earth,
        drawn in the coordinates of the ``projection`` argument of ``result.plot()`` (Equal Earth by default).

    Returns
    -------
    TilingPlotResult
        Result with the axes and captured artists.

    Raises
    ------
    ValueError
        If the result is not from the tiles layout.

    """
    return result.plot_tiling(
        ax=ax,
        show_symbols=show_symbols,
        show_assigned=show_assigned,
        show_unassigned=show_unassigned,
        assigned_facecolor=assigned_facecolor,
        unassigned_facecolor=unassigned_facecolor,
        tile_edgecolor=tile_edgecolor,
        tile_linewidth=tile_linewidth,
        tile_alpha=tile_alpha,
        **kwargs,
    )


# ---------------------------------------------------------------------------
# Private helpers for plot_symbols()
# ---------------------------------------------------------------------------


def _is_mpl_color(value: Any) -> bool:
    """Return True if *value* is a valid matplotlib color specification."""
    import matplotlib.colors as mc

    try:
        return mc.is_color_like(value)
    except Exception:
        return False


def _is_column(name: str, result: SymbolCartogram, source_gdf: gpd.GeoDataFrame | None) -> bool:
    """Return True if *name* exists in any available column source."""
    if source_gdf is not None and name in source_gdf.columns:
        return True
    if name in result.symbols.columns:
        return True
    internal = getattr(result, "_source_gdf", None)
    return bool(internal is not None and name in internal.columns)


def _find_column(
    name: str,
    result: SymbolCartogram,
    source_gdf: gpd.GeoDataFrame | None,
) -> NDArray:
    """Return column values as a 1-D array (length == len(result.symbols)).

    Lookup priority (highest first):
    1. Explicit *source_gdf* argument.
    2. ``result.symbols``.
    3. ``result._source_gdf`` (respecting ``_valid_mask``).

    Raises ``ValueError`` listing available columns when the column is absent.
    """
    n = len(result.symbols)
    has_orig_idx = "original_index" in result.symbols.columns

    # 1. Explicit source_gdf override
    if source_gdf is not None and name in source_gdf.columns:
        arr = source_gdf[name].values
        # Apply valid_mask first to match lengths
        mask = getattr(result, "_valid_mask", None)
        if mask is not None and len(arr) != n:
            arr = source_gdf.loc[mask, name].values
        # Reorder/expand via original_index when present (handles tile_count expansion)
        if has_orig_idx:
            orig_idx = result.symbols["original_index"].values
            if len(arr) > int(orig_idx.max()):
                return arr[orig_idx]
        if len(arr) == n:
            return arr

    # 2. result.symbols
    if name in result.symbols.columns:
        return result.symbols[name].values

    # 3. result._source_gdf
    internal = getattr(result, "_source_gdf", None)
    if internal is not None and name in internal.columns:
        mask = getattr(result, "_valid_mask", None)
        arr = internal.loc[mask, name].values if mask is not None else internal[name].values
        # Reorder/expand via original_index when present
        if has_orig_idx:
            orig_idx = result.symbols["original_index"].values
            if len(arr) > int(orig_idx.max()):
                return arr[orig_idx]
        if len(arr) == n:
            return arr

    # Collect available columns for a helpful error message
    available: set[str] = set(result.symbols.columns)
    if source_gdf is not None:
        available |= set(source_gdf.columns)
    if internal is not None:
        available |= set(internal.columns)
    # Remove private internal columns from the suggestion list
    public = sorted(c for c in available if not c.startswith("_"))
    raise ValueError(f"Column '{name}' not found in symbols or source data. Available columns: {public}")


def _split_cmap(
    cmap_param: Any,
    fallback: Any = "viridis",
) -> tuple[Any, dict[str, Any] | None]:
    """Split a unified cmap parameter into ``(colormap, color_map_dict)``.

    *cmap_param* may be:

    * A colormap name or ``Colormap`` → ``(cmap_param, None)``
    * A ``dict`` of category → color overrides → ``(fallback, cmap_param)``
    * ``None`` → ``(fallback, None)``
    """
    if isinstance(cmap_param, dict):
        return fallback, cmap_param
    if cmap_param is None:
        return fallback, None
    return cmap_param, None


def _is_numeric_values(values: Any) -> bool:
    """Return True for numeric (non-boolean) values, including pandas extension dtypes."""
    import pandas as pd

    dtype = getattr(values, "dtype", None)
    if dtype is None:
        dtype = np.asarray(values).dtype
    return bool(pd.api.types.is_numeric_dtype(dtype) and not pd.api.types.is_bool_dtype(dtype))


@dataclass
class _Mapping:
    """How a column was mapped to colors: the colors, the data role and what the legend needs to redraw the mapping."""

    colors: NDArray
    role: str
    cmap: Any = None
    norm: Normalize | None = None
    cat_colors: dict[str, Any] | None = None
    categories: list[str] | None = None


def _map_colors(
    col_vals: NDArray,
    cmap: Any,
    norm: Any,
    vmin: float | None,
    vmax: float | None,
    style: Any = None,
    channel: str = "fill",
    center: float | None = None,
    categorical: bool | None = None,
) -> _Mapping:
    """Map column values to an ``(n, 4)`` RGBA array with the palette of the data role.

    The role is categorical for non-numeric data (or ``categorical=True``), diverging for a ``center``, else
    sequential. A continuous role uses *cmap*, then the palette of the *style* for the channel, then ``"viridis"``,
    with the normalization of *norm* or the style, else linear from *vmin* to *vmax*. A categorical role takes the
    per-category overrides of a *cmap* dict, then the categorical colors of the style, then ``"tab10"``.
    """
    import matplotlib.colors as mc
    import matplotlib.pyplot as plt

    from ..style import PlotStyle

    style = style if style is not None else PlotStyle.classic()
    is_numeric = _is_numeric_values(col_vals)
    if categorical is True or (categorical is None and not is_numeric):
        role = "categorical"
    else:
        role = "diverging" if center is not None else "sequential"

    if role != "categorical":
        values = col_vals.astype(float)
        cm_spec, _ = _split_cmap(cmap, style.colormap(role, channel) or "viridis")
        cm = plt.get_cmap(cm_spec)
        norm_obj = style.resolve_norm(norm, role, values, center=center, limits=(vmin, vmax))
        if norm_obj is None:
            norm_obj = mc.Normalize(
                vmin=vmin if vmin is not None else float(np.nanmin(values)),
                vmax=vmax if vmax is not None else float(np.nanmax(values)),
            )
        return _Mapping(cm(norm_obj(values)), role, cm, norm_obj)

    col_strs = col_vals.astype(str)
    unique_vals = list(dict.fromkeys(col_strs))  # preserve insertion order
    _, color_map = _split_cmap(cmap)
    style_colors = style.categorical_colors(unique_vals, channel)
    if style_colors is not None:
        cat_colors: dict[str, Any] = {v: mc.to_rgba(c) for v, c in zip(unique_vals, style_colors, strict=True)}
    else:
        qual_cmap = plt.get_cmap("tab10")
        cat_colors = {v: qual_cmap(i % 10) for i, v in enumerate(unique_vals)}
    if color_map:  # per-category overrides
        for k, v in color_map.items():
            cat_colors[str(k)] = mc.to_rgba(v)
    return _Mapping(
        np.array([cat_colors[str(v)] for v in col_strs]), role, cat_colors=cat_colors, categories=unique_vals
    )


def _to_rgba_array(colors: Any, n: int) -> NDArray:
    """Convert any color specification to an ``(n, 4)`` RGBA float32 array."""
    import matplotlib.colors as mc

    arr = np.asarray(colors)

    if arr.ndim == 2 and arr.shape == (n, 4):
        return arr.astype(float)
    if arr.ndim == 2 and arr.shape == (n, 3):
        return np.concatenate([arr.astype(float), np.ones((n, 1))], axis=1)
    if arr.ndim == 1 and len(arr) == n:
        # Array of color strings / tuples
        return np.array([mc.to_rgba(c) for c in arr])

    # Scalar color → broadcast
    return np.tile(mc.to_rgba(colors), (n, 1))


def _resolve_color(
    param: Any,
    result: SymbolCartogram,
    source_gdf: gpd.GeoDataFrame | None,
    cmap: Any,
    norm: Normalize | None,
    vmin: float | None,
    vmax: float | None,
    n: int,
    default: Any = "steelblue",
    style: Any = None,
    channel: str = "fill",
    center: float | None = None,
    categorical: bool | None = None,
) -> tuple[Any, bool, NDArray | None, str | None, _Mapping | None]:
    """Resolve a color parameter to a matplotlib-compatible color specification.

    Returns
    -------
    colors : resolved color(s) - scalar string, or ``(n, 4)`` RGBA array.
    is_mapped : True when driven by a data column (triggers legend).
    col_values : raw column values, or None.
    col_name : column name used, or None.
    mapping : how the column was mapped (for the legend), or None.

    """
    import matplotlib.colors as mc

    if param is None:
        return default, False, None, None, None

    # Pass through matplotlib special edge-color tokens unchanged
    if isinstance(param, str) and param in ("none", "face"):
        return param, False, None, None, None

    if isinstance(param, str):
        is_color = _is_mpl_color(param)
        is_col = _is_column(param, result, source_gdf)

        if is_color and not is_col:
            return param, False, None, None, None

        if is_col:
            if is_color:
                warnings.warn(
                    f"'{param}' is both a valid matplotlib color and a column name. "
                    "Treating it as a column name. Pass an explicit array to suppress "
                    "this warning.",
                    UserWarning,
                    stacklevel=5,
                )
            col_vals = _find_column(param, result, source_gdf)
            mapping = _map_colors(col_vals, cmap, norm, vmin, vmax, style, channel, center, categorical)
            return mapping.colors, True, col_vals, param, mapping

        # Not a color and not a column → try column lookup for a better error
        _find_column(param, result, source_gdf)  # raises ValueError

    # Array-like input
    arr = np.asarray(param)

    # (n, 4) or (n, 3) float arrays → direct RGBA
    if arr.ndim == 2 and arr.shape[0] == n and arr.shape[1] in (3, 4):
        if arr.shape[1] == 3:
            arr = np.concatenate([arr.astype(float), np.ones((n, 1))], axis=1)
        return arr.astype(float), False, None, None, None

    # (n,) numeric → apply colormap
    if arr.ndim == 1 and len(arr) == n and arr.dtype.kind in ("f", "i", "u"):
        mapping = _map_colors(arr.astype(float), cmap, norm, vmin, vmax, style, channel, center, False)
        return mapping.colors, False, arr, None, mapping

    # (n,) object array → list of colors
    if arr.ndim == 1 and len(arr) == n:
        return np.array([mc.to_rgba(str(c)) for c in arr]), False, None, None, None

    raise ValueError(
        f"Cannot interpret {type(param).__name__!r} value as a color specification. "
        f"Expected a color string, column name, or array of length {n}.",
    )


def _resolve_scalar(
    param: Any,
    result: SymbolCartogram,
    source_gdf: gpd.GeoDataFrame | None,
    value_range: tuple[float, float],
    n: int,
    default: float,
    norm: Any = None,
    style: Any = None,
    channel: str | None = None,
) -> tuple[float | NDArray, bool, Any]:
    """Resolve *alpha*, *linewidth* or a label size to a scalar or per-symbol ``(n,)`` array.

    A column is spread over *value_range* by the scale of *norm* or of the channel in *style*.
    Returns ``(value, is_array, scale)``; the scale is ``None`` unless a column was scaled.
    """
    if param is None:
        return default, False, None

    if isinstance(param, int | float):
        return float(param), False, None

    if isinstance(param, str):
        from ..style import PlotStyle

        col_vals = _find_column(param, result, source_gdf).astype(float)
        scale = (style if style is not None else PlotStyle.classic()).unit_scale(col_vals, norm, channel)
        lo, hi = value_range
        return lo + scale(col_vals) * (hi - lo), True, scale

    arr = np.asarray(param, dtype=float)
    if arr.ndim != 1 or len(arr) != n:
        raise ValueError(f"Expected scalar or 1-D array of length {n}, got shape {arr.shape}.")
    return arr, True, None


def _resolve_hatch(
    param: Any,
    result: SymbolCartogram,
    source_gdf: gpd.GeoDataFrame | None,
    hatch_map: dict[str, str] | None,
    n: int,
    cycle: Sequence[str] | None = None,
) -> tuple[list[str] | None, bool, dict[str, str] | None, str | None]:
    """Resolve hatch parameter to a per-symbol list of hatch strings.

    Returns
    -------
    hatch_list : per-symbol list of hatch strings, or None.
    is_mapped : True when driven by a data column (enables hatch legend).
    cat_hatch_map : ordered category → hatch mapping (only when is_mapped).
    col_name : column name used, or None.

    """
    if param is None:
        return None, False, None, None

    if isinstance(param, str):
        if _is_column(param, result, source_gdf):
            col_vals = _find_column(param, result, source_gdf).astype(str)
            unique_vals = list(dict.fromkeys(col_vals))
            patterns = list(cycle) if cycle else _HATCH_DEFAULTS
            _map: dict[str, str] = dict(hatch_map or {})
            for i, v in enumerate(unique_vals):
                if v not in _map:
                    _map[v] = patterns[i % len(patterns)]
            # Build ordered cat→hatch map (only unique values, insertion-order preserved)
            cat_hatch_map = {v: _map[v] for v in unique_vals}
            return [_map.get(v, "") for v in col_vals], True, cat_hatch_map, param
        # Treat as a literal global hatch pattern — not column-driven
        return [param] * n, False, None, None

    lst = list(param)
    if len(lst) != n:
        raise ValueError(f"hatch list length {len(lst)} != number of symbols {n}.")
    return lst, False, None, None


def _add_legend(
    ax: plt.Axes,
    col_values: NDArray,
    col_name: str | None,
    mapping: _Mapping,
    legend_kwargs: dict,
    role: str = "face",
    style: Any = None,
) -> Colorbar | Legend:
    """Attach a colorbar (continuous) or patch legend (categorical) for *mapping* to *ax*.

    Parameters
    ----------
    role : {"face", "edge"}
        ``"face"`` renders filled patches; ``"edge"`` renders hollow patches
        (transparent fill, colored border) so the legend represents edge
        styling.  Only affects the categorical path.

    """
    import matplotlib.patches as mpatches

    from ..style import PlotStyle

    style = style if style is not None else PlotStyle.classic()
    if mapping.role != "categorical":
        cbar_kwds = {k: v for k, v in legend_kwargs.items() if k not in ("title", "loc", "label")}
        label = legend_kwargs.get("label", legend_kwargs.get("title", col_name or ""))
        _fig = ax.get_figure()
        assert _fig is not None  # noqa: S101
        return style.add_colorbar(_fig, ax, mapping.cmap, mapping.norm, label, **cbar_kwds)

    cat_colors = mapping.cat_colors or {}
    unique_vals = mapping.categories or list(cat_colors)
    if role == "edge":
        handles = [mpatches.Patch(facecolor="none", edgecolor=cat_colors[v], linewidth=2, label=v) for v in unique_vals]
    else:
        handles = [mpatches.Patch(facecolor=cat_colors[v], label=v) for v in unique_vals]

    legend_patch_kwds = {k: v for k, v in legend_kwargs.items() if k not in ("shrink", "orientation")}
    if col_name and "title" not in legend_patch_kwds:
        legend_patch_kwds["title"] = col_name

    # If there is already a legend on the axes, preserve it with add_artist
    # before drawing the new one, so both are visible simultaneously.
    existing = ax.get_legend()
    if existing is not None:
        ax.add_artist(existing)
    ax.legend(handles=handles, **legend_patch_kwds)
    leg = ax.get_legend()
    assert leg is not None  # noqa: S101
    return leg


def _add_hatch_legend(
    ax: plt.Axes,
    cat_hatch_map: dict[str, str],
    col_name: str | None,
    legend_kwargs: dict,
) -> Legend:
    """Attach a patch legend showing hatch-pattern ↔ category mappings.

    Parameters
    ----------
    cat_hatch_map : dict
        Ordered mapping of category label → matplotlib hatch pattern string.
    col_name : str or None
        Column name used as the legend title (when not overridden via
        ``legend_kwargs["title"]``).
    legend_kwargs : dict
        Standard ``Axes.legend()`` keyword arguments.  An optional nested
        ``"patch_kw"`` key controls the visual appearance of the legend
        patches themselves (``facecolor``, ``edgecolor``, ``linewidth``):

        .. code-block:: python

            hatch_legend_kwargs={
                "title": "Land use",
                "loc": "upper left",
                "patch_kw": {"facecolor": "lightyellow", "edgecolor": "darkgreen"},
            }

        Defaults: ``facecolor="none"``, ``edgecolor="black"``, ``linewidth=1.5``.

    """
    import matplotlib.patches as mpatches

    # Extract patch appearance overrides from the nested "patch_kw" key
    patch_kw_user: dict[str, Any] = legend_kwargs.get("patch_kw", {})
    patch_defaults = {"facecolor": "none", "edgecolor": "black", "linewidth": 1.5}
    patch_kw = {**patch_defaults, **patch_kw_user}

    handles = [mpatches.Patch(hatch=h if h else None, label=cat, **patch_kw) for cat, h in cat_hatch_map.items()]

    legend_kw = {k: v for k, v in legend_kwargs.items() if k not in ("shrink", "orientation", "patch_kw")}
    if col_name and "title" not in legend_kw:
        legend_kw["title"] = col_name

    existing = ax.get_legend()
    if existing is not None:
        ax.add_artist(existing)
    ax.legend(handles=handles, **legend_kw)
    leg = ax.get_legend()
    assert leg is not None  # noqa: S101
    return leg


# ---------------------------------------------------------------------------
# Public function
# ---------------------------------------------------------------------------


def _symbol_patch(geom: Any) -> Any:
    """One patch for the geometry of a symbol, which has several parts when it is split at longitude 180."""
    from matplotlib.patches import PathPatch
    from matplotlib.patches import Polygon as MplPolygon
    from matplotlib.path import Path

    if geom.is_empty:  # behind the horizon of an orthographic view; a patch per symbol is kept
        return MplPolygon(np.empty((0, 2)), closed=False)
    if geom.geom_type == "Polygon":
        return MplPolygon(np.array(geom.exterior.coords), closed=True)
    rings = [ring for part in geom.geoms for ring in (part.exterior, *part.interiors)]
    return PathPatch(Path.make_compound_path(*(Path(np.array(ring.coords), closed=True) for ring in rings)))


@deprecated_params(
    _both="new",
    legend_kwargs="legend_kwds",
    edge_legend_kwargs="edge_legend_kwds",
    hatch_legend_kwargs="hatch_legend_kwds",
    linewidth_legend_kwargs="linewidth_legend_kwds",
    alpha_legend_kwargs="alpha_legend_kwds",
    label_legend_kwargs="label_legend_kwds",
    labels="label",
)
@styled
def plot_symbols(
    result: SymbolCartogram,
    ax: plt.Axes | None = None,
    figsize: tuple[float, float] = (10, 8),
    *,
    source_gdf: gpd.GeoDataFrame | None = None,
    # Fill
    facecolor: Any = None,
    cmap: Any = None,
    norm: Normalize | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    # Transparency
    alpha: float | str | Sequence | None = None,
    alpha_range: tuple[float, float] | None = None,
    alpha_norm: Any = None,
    # Edge
    edgecolor: Any = None,
    edge_cmap: str | dict | None = None,
    linewidth: float | str | Sequence | None = None,
    linewidth_range: tuple[float, float] | None = None,
    linewidth_norm: Any = None,
    # Hatch
    hatch: str | Sequence | None = None,
    hatch_map: dict[str, str] | None = None,
    # Legend
    legend: bool = True,
    legend_kwargs: dict | None = None,
    edge_legend: bool = True,
    edge_legend_kwargs: dict | None = None,
    hatch_legend: bool = True,
    hatch_legend_kwargs: dict | None = None,
    linewidth_legend: bool = True,
    linewidth_legend_kwargs: dict | None = None,
    alpha_legend: bool = True,
    alpha_legend_kwargs: dict | None = None,
    # Labels
    labels: str | Sequence | None = None,
    label_color: Any = None,
    label_cmap: str | dict | None = None,
    label_legend: bool = True,
    label_legend_kwargs: dict | None = None,
    label_fontsize: float | str | Sequence | None = None,
    label_fontsize_range: tuple[float, float] | None = None,
    label_fontsize_norm: Any = None,
    label_kwargs: dict | None = None,
    # Other
    center: float | None = None,
    categorical: bool | None = None,
    zorder: int = 1,
    title: str | None = None,
) -> SymbolsPlotResult:
    """Plot a symbol cartogram with rich, per-symbol visual styling.

    Every visual property can be specified in three ways:

    * **Globally** - a scalar value or color string applied to all symbols.
    * **Data-driven** - a column name (``str``) looked up in the cartogram or
      source data and mapped to the visual channel.
    * **Explicitly per-symbol** - a list or NumPy array with one value per symbol.

    The ``style`` keyword (a ``PlotStyle`` or a registered name; default: the style of the block or session, else
    ``"default"``) sets the look of the plot: the surface, the palettes by data role, the edge, line width and alpha
    of the symbols, the colorbars and the label size.

    Parameters
    ----------
    result : SymbolCartogram
        Cartogram to visualize.
    ax : plt.Axes, optional
        Axes to draw on.  A new figure is created when not provided.
    figsize : tuple
        Figure size when creating a new figure.
    source_gdf : gpd.GeoDataFrame, optional
        External GeoDataFrame used for column lookups (highest priority).
        Useful when you want to color by a column not stored on the
        cartogram itself, e.g. ``result.plot(source_gdf=my_gdf, facecolor="gdp")``.
    facecolor : color, column name, or array-like, optional
        Symbol fill color.  Accepts:

        * A matplotlib color string (``"steelblue"``, ``"#2ca02c"``).
        * A column name → numeric columns are mapped through *cmap* / *norm*;
          categorical columns are auto-assigned colors from a qualitative
          palette (``"tab10"``), overridable by passing a dict to *cmap*.
        * A 1-D numeric array of length *n* → mapped through *cmap* / *norm*.
        * An ``(n, 3)`` or ``(n, 4)`` float array of RGB / RGBA values.
        * A list of color strings or RGBA tuples, one per symbol.

        Defaults to the fill of the style, else ``"steelblue"``, when *None*.
    cmap : str, Colormap or dict, optional
        Colormap for data-driven *facecolor*.  Pass a **colormap name** string
        for numeric columns (e.g. ``"viridis"``) or a ``dict`` of
        ``{category: color}`` for categorical columns
        (e.g. ``{"Europe": "#2ca02c", "Africa": "#d62728"}``).
        Unspecified categories take the categorical colors of the style,
        else ``"tab10"``. Defaults to the sequential palette of the style (the
        diverging palette with *center*), else ``"viridis"``.
    norm : matplotlib Normalize or {"linear", "sqrt", "log", "auto"}, optional
        Custom normalization for the colormap: an instance, or the scale of
        the style's normalization.
    vmin, vmax : float, optional
        Explicit data range for the colormap normalization; it fixes a linear
        normalization unless a scale is named.
    alpha : float, column name, or array-like, optional
        Symbol opacity (0 = transparent, 1 = opaque).

        * Scalar float → global opacity.
        * Column name → spread over *alpha_range* (see *alpha_norm*).
        * 1-D array of floats → per-symbol opacity.

        Defaults to the alpha of the style, else ``0.9``.
    alpha_range : (float, float)
        ``(min_alpha, max_alpha)`` used when *alpha* is a column name.
        Defaults to the range of the alpha channel of the style, else ``(0.2, 1.0)``.
    alpha_norm : str or Normalize, optional
        How a column of *alpha* is spread over *alpha_range*: ``"linear"``, ``"sqrt"``, ``"log"`` (positive data),
        ``"auto"`` (log when the data spans more than a decade), ``"rank"`` (equal steps for equal numbers of
        symbols) or a ``Normalize`` instance. Defaults to the scale of the alpha channel of the style, else linear.
    edgecolor : color, column name, or array-like, optional
        Symbol edge color.  Accepts the same forms as *facecolor*.
        Defaults to the edge color of the style, else ``"none"`` (no visible border); when *linewidth* is
        data-driven or *hatch* is set, the stroke color of the style, else ``"black"``.
    edge_cmap : str or dict, optional
        Colormap for edge color mapping.  Accepts the same forms as *cmap*
        (string name for numeric, dict for categorical).
        Falls back to *cmap* (string only) when ``None``.
    linewidth : float, column name, or array-like, optional
        Edge line width.

        * Scalar float → global width.
        * Column name → spread over *linewidth_range* (see *linewidth_norm*).
        * 1-D array → per-symbol widths.

        Defaults to the line width of the style, else ``0.5``.
    linewidth_range : (float, float)
        ``(min_lw, max_lw)`` used when *linewidth* is a column name.
        Defaults to the range of the linewidth channel of the style, else ``(0.5, 3.0)``.
    linewidth_norm : str or Normalize, optional
        How a column of *linewidth* is spread over *linewidth_range*: ``"linear"``, ``"sqrt"``, ``"log"`` (positive data),
        ``"auto"`` (log when the data spans more than a decade), ``"rank"`` (equal steps for equal numbers of
        symbols) or a ``Normalize`` instance. Defaults to the scale of the linewidth channel of the style, else linear.
    hatch : str, column name, or sequence, optional
        Fill hatching.

        * A matplotlib hatch pattern string (``"///"``, ``"..."``, etc.) →
          applied globally.
        * A column name → each unique category is assigned a hatch pattern
          from *_HATCH_DEFAULTS*, overridable via *hatch_map*.
        * A list / array of pattern strings, one per symbol.

        .. note::
            Hatching is only visible when *edgecolor* is not ``"none"``.
            A ``UserWarning`` is raised when hatching is requested without a
            visible edge color.
    hatch_map : dict, optional
        Per-category hatch overrides used when *hatch* is a column name.
        Example: ``{"urban": "///", "rural": "...", "forest": "ooo"}``.
    legend : bool
        Whether to display a colorbar (numeric column) or patch legend
        (categorical column) when *facecolor* is data-driven.  Default ``True``.
    legend_kwargs : dict, optional
        Extra keyword arguments forwarded to ``Figure.colorbar()`` (numeric)
        or ``Axes.legend()`` (categorical).  Use ``"title"`` to set the
        legend label.
    edge_legend : bool
        Whether to display a separate legend for *edgecolor* when it is
        data-driven from a **different** column than *facecolor*.
        When both map the same column, only one legend is shown.  Default ``True``.
    edge_legend_kwargs : dict, optional
        Same as *legend_kwargs* but for the edge-color legend.
    hatch_legend : bool
        Whether to display a patch legend showing the hatch-pattern ↔ category
        mapping when *hatch* is a data-driven column name.  Default ``True``.
        Has no effect when *hatch* is a global pattern string or a list.
    hatch_legend_kwargs : dict, optional
        Standard ``Axes.legend()`` keyword arguments for the hatch legend.
        Additionally accepts a nested ``"patch_kw"`` key (dict) for patch
        appearance (``facecolor``, ``edgecolor``, ``linewidth``):

        .. code-block:: python

            hatch_legend_kwargs={
                "title": "Land use",
                "loc": "lower left",
                "patch_kw": {"facecolor": "lightyellow", "edgecolor": "darkgreen"},
            }
    linewidth_legend : bool
        Show a discrete line-sample legend when *linewidth* is data-driven.
        Displays ~5 representative values as gray lines of increasing thickness.
        Default ``True``.
    linewidth_legend_kwargs : dict, optional
        ``Axes.legend()`` kwargs for the linewidth legend.
        Use ``"title"`` to override the legend title.
    labels : str, column name, or sequence, optional
        Per-symbol text labels.

        * A column name → string representation of each value is used.
        * A list / array of strings, one per symbol.
        * ``None`` → no labels (default).
    label_color : color, column name, or array-like, optional
        Text color for the labels.  Accepts the same forms as *facecolor*.
        Defaults to the text color of the style, else black.
    label_cmap : str or dict, optional
        Colormap for data-driven *label_color*.  Accepts the same forms as
        *cmap*.  Falls back to *cmap* (string only) when ``None``.
    label_fontsize : float, column name, or array-like, optional
        Font size for labels.

        * Scalar float → global size.
        * Column name → linearly interpolated into *label_fontsize_range*.
        * 1-D array → per-symbol sizes.

        Defaults to the annotation size of the style, else ``8``.
    label_fontsize_range : (float, float)
        ``(min, max)`` font-size range when *label_fontsize* is a column name.
        Defaults to the range of the label channel of the style, else ``(6.0, 14.0)``.
    label_fontsize_norm : str or Normalize, optional
        How a column of *label_fontsize* is spread over *label_fontsize_range*: ``"linear"``, ``"sqrt"``, ``"log"`` (positive data),
        ``"auto"`` (log when the data spans more than a decade), ``"rank"`` (equal steps for equal numbers of
        symbols) or a ``Normalize`` instance. Defaults to the scale of the label channel of the style, else linear.
    label_kwargs : dict, optional
        Additional keyword arguments forwarded to ``Axes.text()`` for every
        label (e.g. ``{"fontweight": "bold", "ha": "left"}``).
    zorder : int
        Matplotlib drawing order for symbol patches.  Labels are placed at
        ``zorder + 1``.  Default ``1``.
    center : float, optional
        Treat numeric data-driven colors as diverging around this value.
    categorical : bool, optional
        Force (True) or prevent (False) the categorical treatment of a
        data-driven color; by default the data type decides.
    title : str, optional
        Axes title.

    Returns
    -------
    plt.Axes
        The axes containing the plot.

    Examples
    --------
    >>> # Global style
    >>> _ = result.plot(facecolor="steelblue", edgecolor="white", linewidth=0.8)

    >>> # Data-driven fill → automatic colorbar
    >>> _ = result.plot(facecolor="gdp_per_capita", cmap="YlOrRd")

    >>> # Data-driven edge color → second legend auto-added
    >>> _ = result.plot(facecolor="steelblue", edgecolor="region")

    >>> # Both fill and edge from different columns → two legends
    >>> _ = result.plot(facecolor="pop_est", cmap="YlOrRd",
    ...             edgecolor="region", edge_cmap="Set1")

    >>> # Categorical fill with qualitative palette
    >>> _ = result.plot(facecolor="continent")

    >>> # Categorical fill with partial color overrides
    >>> _ = result.plot(facecolor="continent",
    ...             cmap={"Europe": "#2ca02c", "Africa": "#d62728"})

    >>> # Per-symbol alpha driven by a column
    >>> _ = result.plot(facecolor="steelblue",
    ...             alpha="population", alpha_range=(0.3, 1.0))

    >>> # Hatching by category — hatch legend added automatically
    >>> _ = result.plot(facecolor="lightgray", edgecolor="black",
    ...             hatch="land_use",
    ...             hatch_map={"urban": "///", "rural": "...", "forest": "ooo"})

    >>> # Hatch legend with custom patch appearance
    >>> _ = result.plot(facecolor="whitesmoke", edgecolor="black",
    ...             hatch="region",
    ...             hatch_legend_kwargs={"title": "Region",
    ...                                "patch_kw": {"facecolor": "lightyellow"}})

    >>> # Explicit per-symbol array (e.g. random colors)
    >>> import numpy as np
    >>> _ = result.plot(facecolor=np.random.rand(len(result.symbols), 4), legend=False)

    >>> # Labels from a column
    >>> _ = result.plot(facecolor="pop_est", labels="name")

    >>> # Labels with per-symbol color
    >>> _ = result.plot(facecolor="steelblue", labels="iso_a3",
    ...             label_color="region", label_fontsize=7)

    >>> # Look up columns from an external GeoDataFrame
    >>> _ = result.plot(source_gdf=world_gdf, facecolor="gdp_md_est",
    ...             labels="name", cmap="plasma")

    """
    from collections import defaultdict

    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from matplotlib.collections import PatchCollection

    from .plot_results import SymbolsPlotResult

    st = resolve_style()
    if alpha is None:
        alpha = st.channel_value("alpha", 0.9)
    if alpha_range is None:
        alpha_range = st.channel_range("alpha", (0.2, 1.0))
    edge_given = edgecolor is not None
    if edgecolor is None:
        if hatch is not None or (linewidth is not None and not isinstance(linewidth, (int, float))):
            edgecolor = st.channel_value("stroke", "black")  # an edge that carries data has to be seen
        else:
            edgecolor = st.channel_value("edge", "none")
    if linewidth is None:
        linewidth = st.channel_value("linewidth", 0.5)
    if linewidth_range is None:
        linewidth_range = st.channel_range("linewidth", (0.5, 3.0))
    if label_fontsize is None:
        label_fontsize = st.annotation_size or 8
    if label_fontsize_range is None:
        label_fontsize_range = st.channel_range("label", (6.0, 14.0))
    if label_color is None:
        label_color = mpl.rcParams["text.color"]

    symbols = result.symbols
    n = len(symbols)

    if ax is None:
        _, ax = plt.subplots(figsize=figsize)

    # Warn when hatching would be invisible
    if hatch is not None and edge_given and edgecolor == "none":
        warnings.warn(
            "hatch is set but edgecolor='none'. "
            "Hatching requires a visible edge color. "
            "Set edgecolor to a color such as 'black'.",
            UserWarning,
            stacklevel=2,
        )

    # --- Resolve visual properties ---
    face_colors, is_mapped, col_values, col_name, face_mapping = _resolve_color(
        facecolor,
        result,
        source_gdf,
        cmap,
        norm,
        vmin,
        vmax,
        n,
        default=st.channel_value("fill", "steelblue"),
        style=st,
        channel="fill",
        center=center,
        categorical=categorical,
    )

    alpha_col_name: str | None = None
    if isinstance(alpha, str) and _is_column(alpha, result, source_gdf):
        alpha_col_name = alpha

    alpha_val, alpha_is_arr, alpha_scale = _resolve_scalar(
        alpha, result, source_gdf, alpha_range, n, default=0.9, norm=alpha_norm, style=st, channel="alpha"
    )

    # Don't inherit a facecolor categorical dict for edges — only inherit string cmaps
    _edge_cmap: Any = edge_cmap if edge_cmap is not None else (None if isinstance(cmap, dict) else cmap)
    edge_colors, edge_is_mapped, edge_col_values, edge_col_name, edge_mapping = _resolve_color(
        edgecolor,
        result,
        source_gdf,
        _edge_cmap,
        None,
        None,
        None,
        n,
        default="none",
        style=st,
        channel="edge",
    )

    lw_col_name: str | None = None
    if isinstance(linewidth, str) and _is_column(linewidth, result, source_gdf):
        lw_col_name = linewidth

    lw_val, lw_is_arr, lw_scale = _resolve_scalar(
        linewidth,
        result,
        source_gdf,
        linewidth_range,
        n,
        default=0.5,
        norm=linewidth_norm,
        style=st,
        channel="linewidth",
    )

    hatch_list, hatch_is_mapped, cat_hatch_map, hatch_col_name = _resolve_hatch(
        hatch, result, source_gdf, hatch_map, n, st.hatch_cycle
    )

    # Capture base facecolor before it gets overwritten — needed for alpha colorbar.
    face_colors_base = face_colors

    # --- Bake per-symbol alpha into RGBA facecolor ---
    if alpha_is_arr:
        face_rgba = _to_rgba_array(face_colors, n)
        face_rgba = face_rgba.copy()
        face_rgba[:, 3] = np.clip(np.asarray(alpha_val), 0.0, 1.0)
        face_colors = face_rgba
        collection_alpha = None
    else:
        collection_alpha = float(alpha_val) if alpha_val is not None else None

    # --- Build Shapely exterior → matplotlib Polygon patches ---
    patches = [_symbol_patch(geom) for geom in symbols.geometry]

    # --- Render ---
    symbol_collections: list[PatchCollection] = []

    if hatch_list is None:
        # Single PatchCollection - most efficient path
        pc = PatchCollection(
            patches,
            facecolors=face_colors,
            edgecolors=edge_colors,
            linewidths=lw_val,
            alpha=collection_alpha,
            zorder=zorder,
        )
        ax.add_collection(pc)
        symbol_collections.append(pc)
    else:
        # Per-patch hatching requires one PatchCollection per unique hatch
        # because matplotlib applies a single hatch per collection.
        face_rgba = _to_rgba_array(face_colors, n)
        if collection_alpha is not None:
            face_rgba = face_rgba.copy()
            face_rgba[:, 3] = np.clip(collection_alpha, 0.0, 1.0)

        lw_arr = np.asarray(lw_val) if lw_is_arr else None
        groups: dict[str, list[int]] = defaultdict(list)
        for i, h in enumerate(hatch_list):
            groups[h].append(i)

        for h, indices in groups.items():
            group_patches = [patches[i] for i in indices]
            fc = face_rgba[indices]
            lw = lw_arr[indices] if lw_arr is not None else lw_val
            # Per-group edge colors
            ec = edge_colors[indices] if isinstance(edge_colors, np.ndarray) and edge_colors.ndim == 2 else edge_colors

            pc = PatchCollection(
                group_patches,
                facecolors=fc,
                edgecolors=ec,
                linewidths=lw,
                hatch=h if h else None,
                zorder=zorder,
            )
            ax.add_collection(pc)
            symbol_collections.append(pc)

    # --- Legend / colorbar for facecolor ---
    face_colorbar = None
    face_legend = None
    if legend and is_mapped and col_values is not None and face_mapping is not None:
        art = _add_legend(ax, col_values, col_name, face_mapping, legend_kwargs or {}, role="face", style=st)
        from matplotlib.colorbar import Colorbar as _Colorbar

        if isinstance(art, _Colorbar):
            face_colorbar = art
        else:
            face_legend = art

    # --- Legend for hatch patterns (only when column-driven) ---
    hatch_legend_art = None
    if hatch_legend and hatch_is_mapped and cat_hatch_map:
        hatch_legend_art = _add_hatch_legend(ax, cat_hatch_map, hatch_col_name, hatch_legend_kwargs or {})

    # --- Legend for edgecolor (only when mapped from a different column) ---
    edge_colorbar = None
    edge_legend_art = None
    if (
        edge_legend
        and edge_is_mapped
        and edge_col_values is not None
        and edge_mapping is not None
        and edge_col_name != col_name  # skip if same column already has a legend
    ):
        art = _add_legend(
            ax, edge_col_values, edge_col_name, edge_mapping, edge_legend_kwargs or {}, role="edge", style=st
        )
        from matplotlib.colorbar import Colorbar as _Colorbar

        if isinstance(art, _Colorbar):
            edge_colorbar = art
        else:
            edge_legend_art = art

    # --- Discrete legend for linewidth (only when column-driven) ---
    lw_legend_art = None
    if linewidth_legend and lw_is_arr and lw_col_name is not None:
        import matplotlib.lines as mlines

        n_steps = 5
        steps = np.linspace(0.0, 1.0, n_steps)
        data_vals = lw_scale.inverse(steps)
        lo_lw, hi_lw = linewidth_range
        lw_steps = lo_lw + steps * (hi_lw - lo_lw)
        key_color = edge_colors if isinstance(edge_colors, str) else st.channel_value("stroke", "black")
        handles = [
            mlines.Line2D([], [], color=key_color, linewidth=float(lw), label=f"{dv:.3g}")
            for dv, lw in zip(data_vals, lw_steps, strict=False)
        ]
        _lkwds = dict(linewidth_legend_kwargs or {})
        if "title" not in _lkwds:
            _lkwds["title"] = lw_col_name
        existing = ax.get_legend()
        if existing is not None:
            ax.add_artist(existing)
        lw_legend_art = ax.legend(handles=handles, **_lkwds)

    # --- Colorbar for alpha (only when alpha is column-driven, facecolor is constant) ---
    alpha_colorbar = None
    if (
        alpha_legend
        and alpha_is_arr
        and alpha_col_name is not None
        and not is_mapped  # facecolor is not data-driven
        and not isinstance(face_colors_base, np.ndarray)  # facecolor is a scalar color
    ):
        import matplotlib.colors as mc

        base_rgba = mc.to_rgba(face_colors_base)
        lo, hi = alpha_range
        n_steps = 256
        alphas = np.linspace(lo, hi, n_steps)
        cmap_colors = np.column_stack([
            np.full(n_steps, base_rgba[0]),
            np.full(n_steps, base_rgba[1]),
            np.full(n_steps, base_rgba[2]),
            alphas,
        ])
        _alpha_cmap = mc.LinearSegmentedColormap.from_list("_alpha", cmap_colors)
        _akwds = {k: v for k, v in (alpha_legend_kwargs or {}).items() if k not in ("title", "loc", "label")}
        _alabel = (alpha_legend_kwargs or {}).get(
            "label", (alpha_legend_kwargs or {}).get("title", alpha_col_name or "")
        )
        _fig = ax.get_figure()
        assert _fig is not None  # noqa: S101
        if alpha_scale.name == "linear":
            _anorm = mc.Normalize(vmin=alpha_scale.low, vmax=alpha_scale.high)
            alpha_colorbar = st.add_colorbar(_fig, ax, _alpha_cmap, _anorm, _alabel, **_akwds)
        else:
            # the data is spread non-linearly: the bar runs over the scaled unit interval, with ticks at data values
            alpha_colorbar = st.add_colorbar(_fig, ax, _alpha_cmap, mc.Normalize(vmin=0.0, vmax=1.0), _alabel, **_akwds)
            ticks = np.linspace(0.0, 1.0, 5)
            alpha_colorbar.set_ticks(ticks)
            alpha_colorbar.set_ticklabels([f"{v:.3g}" for v in alpha_scale.inverse(ticks)])

    # --- Per-symbol labels ---
    label_artists: list[Any] = []
    lc_is_mapped = False
    lc_col_values: NDArray | None = None
    lc_col_name: str | None = None
    if labels is not None:
        # Resolve label texts
        if isinstance(labels, str) and _is_column(labels, result, source_gdf):
            label_texts = [str(v) for v in _find_column(labels, result, source_gdf)]
        else:
            label_list = list(labels) if not isinstance(labels, str) else [labels] * n
            if len(label_list) != n:
                raise ValueError(f"label list length {len(label_list)} != number of symbols {n}.")
            label_texts = [str(v) for v in label_list]

        # Resolve label colors to a per-symbol list
        # Use label_cmap when provided; fall back to cmap only if it's a string
        _label_cmap: Any = label_cmap if label_cmap is not None else (None if isinstance(cmap, dict) else cmap)
        lc_colors, lc_is_mapped, lc_col_values, lc_col_name, lc_mapping = _resolve_color(
            label_color,
            result,
            source_gdf,
            _label_cmap,
            None,
            None,
            None,
            n,
            default=mpl.rcParams["text.color"],
            style=st,
            channel="label",
        )
        if isinstance(lc_colors, np.ndarray) and lc_colors.ndim == 2:
            # RGBA array → list of tuples
            label_colors_list: list[Any] = [tuple(lc_colors[i]) for i in range(n)]
        elif isinstance(lc_colors, list):
            label_colors_list = lc_colors
        else:
            # Scalar color → broadcast
            label_colors_list = [lc_colors] * n

        # Resolve label fontsize
        fs_val, fs_is_arr, _ = _resolve_scalar(
            label_fontsize,
            result,
            source_gdf,
            label_fontsize_range,
            n,
            default=8.0,
            norm=label_fontsize_norm,
            style=st,
            channel="label",
        )
        fs_arr = np.asarray(fs_val) if fs_is_arr else None

        xs = result.symbols["_symbol_x"].values
        ys = result.symbols["_symbol_y"].values
        _lkw = {"ha": "center", "va": "center", **(label_kwargs or {})}

        for i, (x, y, text) in enumerate(zip(xs, ys, label_texts, strict=False)):
            fs_i = float(fs_arr[i]) if fs_arr is not None else float(fs_val)
            shown = bool(np.isfinite(x) and np.isfinite(y))  # not behind the horizon of an orthographic view
            t = ax.text(
                x if shown else 0.0,
                y if shown else 0.0,
                text,
                visible=shown,
                color=label_colors_list[i],
                fontsize=fs_i,
                zorder=zorder + 1,
                **_lkw,
            )
            label_artists.append(t)

    # --- Legend / colorbar for label_color (only when different from facecolor column) ---
    label_colorbar = None
    label_legend_art = None
    if (
        label_legend
        and lc_is_mapped
        and lc_col_values is not None
        and lc_mapping is not None
        and lc_col_name != col_name  # skip if same column already has a face legend
    ):
        art = _add_legend(ax, lc_col_values, lc_col_name, lc_mapping, label_legend_kwargs or {}, role="face", style=st)
        from matplotlib.colorbar import Colorbar as _Colorbar

        if isinstance(art, _Colorbar):
            label_colorbar = art
        else:
            label_legend_art = art

    ax.autoscale_view()
    ax.set_aspect("equal")
    ax.set_axis_off()

    if title is not None:
        ax.set_title(title)

    return SymbolsPlotResult(
        ax=ax,
        collections=symbol_collections,
        labels=label_artists,
        colorbar=face_colorbar,
        edge_colorbar=edge_colorbar,
        alpha_colorbar=alpha_colorbar,
        label_colorbar=label_colorbar,
        legend=face_legend,
        hatch_legend=hatch_legend_art,
        edge_legend=edge_legend_art,
        linewidth_legend=lw_legend_art,
        label_legend=label_legend_art,
    )
