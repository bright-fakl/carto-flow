"""Visualization utilities for Voronoi cartogram results.

Functions
---------
plot_cartogram
    Plot Voronoi cells, optionally colored by a data column.
plot_comparison
    Side-by-side comparison of original geometries vs Voronoi cells.
plot_convergence
    Plot the largest step of each Lloyd iteration.
plot_displacement
    Centroids and displacement arrows on a single axis.
plot_topology
    Topology issues (satellites, violated adjacency, misaligned orientation)
    overlaid on the Voronoi cells.
plot_topology_repair
    Before/after comparison of a topology repair operation.
plot_compactness
    Per-cell inertia (distance to group centroid) as a choropleth — shows
    which cells the compactness repair considers outliers.

Examples
--------
>>> from carto_flow.voronoi_cartogram import create_voronoi_cartogram
>>> from carto_flow.voronoi_cartogram.visualization import plot_comparison, plot_convergence
>>> result = create_voronoi_cartogram(gdf)
>>> _ = plot_comparison(gdf, result)
>>> _ = plot_convergence(result)
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import numpy as np

from .._fill import Fill, plot_fill
from .._plot_params import deprecated_params, resolve_fill
from ..style import resolve_style, styled

if TYPE_CHECKING:
    import geopandas as gpd

    from .result import TopologyAnalysis, TopologyRepairReport, VoronoiCartogram, VoronoiPlotResult

__all__ = [
    "plot_cartogram",
    "plot_compactness",
    "plot_comparison",
    "plot_convergence",
    "plot_displacement",
    "plot_topology",
    "plot_topology_repair",
]


# ---------------------------------------------------------------------------
# plot_cartogram
# ---------------------------------------------------------------------------


_BUILTIN_FILLS = ("area_error_pct",)


def _resolve_fill(facecolor: Any, result: VoronoiCartogram, stacklevel: int = 4) -> tuple[str, Any]:
    """Resolve ``facecolor`` of a Voronoi plot: ``("categorical", None)``, ``("builtin" | "column", name)``,
    ``("array", values)`` or ``("color", literal)``.

    A string is a column of the source GeoDataFrame, the built-in quantity ``"area_error_pct"`` (the signed area
    error of the cells) or a color, in this order (see :func:`carto_flow._plot_params.resolve_fill`).
    """
    columns = result._source_gdf.columns if result._source_gdf is not None else ()
    builtins = _BUILTIN_FILLS if result.area_errors is not None else ()
    kind, value = resolve_fill(facecolor, columns, builtins, n=len(result.cells), stacklevel=stacklevel)
    if kind == "none":
        return "categorical", None
    return ("array" if kind == "values" else kind), value


def _fill_of(
    gdf: Any,
    kind: str,
    value: Any,
    area_errors: Any,
    column_values: Any,
    categorical: bool | None,
    center: float | None,
) -> tuple[Any, Fill, str, bool]:
    """The cells (a copy with the data column added), their ``Fill``, the default colormap and whether the fill is
    categorical, for a fill resolved by :func:`_resolve_fill`."""
    import pandas as pd

    gdf = gdf.copy()
    if kind == "categorical":
        gdf["_idx"] = np.arange(len(gdf))
        return gdf, Fill({"column": "_idx"}, "categorical", "_idx"), "tab20", True
    if kind == "color":
        return gdf, Fill({"facecolor": value}), "viridis", False
    if kind == "builtin":
        gdf["area_error_pct"] = area_errors
        return gdf, Fill({"column": "area_error_pct"}, "diverging", "area_error_pct", "Area error %"), "RdBu_r", False
    column, label = ("_facecolor", None) if kind == "array" else (value, value)
    gdf[column] = value if kind == "array" else column_values
    numeric = pd.api.types.is_numeric_dtype(gdf[column]) and not pd.api.types.is_bool_dtype(gdf[column])
    if categorical is True or (categorical is None and not numeric):
        role = "categorical"
    else:
        role = "diverging" if center is not None else "sequential"
    return gdf, Fill({"column": column}, role, column, label), "viridis", role == "categorical" and bool(categorical)


@deprecated_params(facecolor="column", legend_kwargs="legend_kwds")
def plot_cartogram(
    result: VoronoiCartogram,
    facecolor: Any = None,
    cmap: Any = None,
    show_edges: bool = True,
    legend: bool = False,
    labels: bool | str | list[str] | None = None,
    label_fontsize: float | None = None,
    label_color: str | None = None,
    label_location: str = "centroid",
    ax: Any | None = None,
    legend_kwargs: dict | None = None,
    legend_label: str | None = None,
    norm: Any = None,
    center: float | None = None,
    categorical: bool | None = None,
    style: Any = None,
    projection: Any = "auto",
    **kwargs: Any,
) -> VoronoiPlotResult:
    """Plot Voronoi cells.

    Parameters
    ----------
    result : VoronoiCartogram
        The cartogram to plot.
    facecolor : str, array-like, or None
        Fill of the cells.  ``None`` (default) colors each cell with a distinct
        categorical color derived from its index.  A column of the source
        GeoDataFrame gives a choropleth; ``"area_error_pct"`` plots the signed
        per-cell area error as a diverging choropleth; a numeric array with one
        value per cell is colored by value; a color (a string or an array of
        colors) fills all cells.  A string that is a column and also the
        built-in quantity or a color is read as the column, then as the
        built-in quantity, and a warning is issued.
    cmap : str, Colormap, dict, or None
        Colormap of the data. Defaults to the palette of the style for the data role (categorical colors for the
        cells of ``facecolor=None``, diverging for ``"area_error_pct"``, sequential for other numeric data), else
        ``"tab20"``, ``"RdBu_r"`` and ``"viridis"``.
    show_edges : bool
        Draw cell borders.  Default ``True``. Their color and width are the edge and linewidth of the style, else
        black and 0.4.
    legend : bool
        Show a legend or colorbar.  Default ``False``.
    legend_kwargs : dict, optional
        Keyword arguments of the legend or colorbar. A ``"label"`` key sets the label of a colorbar.
    legend_label : str, optional
        Label of the colorbar. Defaults to the name of the data.
    norm : Normalize, {"linear", "sqrt", "log", "auto"}, optional
        Normalization of continuous data: an instance, or the scale of the style's normalization. A ``vmin`` or
        ``vmax`` fixes a linear normalization unless a scale is named.
    center : float, optional
        Treat the data as diverging around this value.
    categorical : bool, optional
        Force (True) or prevent (False) the categorical treatment of the data; by default the data type decides.
    style : PlotStyle or str, optional
        Style of the plot (default: the style of the block or session, else ``"default"``).
    labels : bool, str, list of str, or None
        Annotate each cell with a text label.

        * ``True`` — use the source GeoDataFrame index values.
        * ``str`` — column name in the source GeoDataFrame.
        * ``list[str]`` — explicit label strings (length must equal number of
          cells).
        * ``None`` / ``False`` — no labels (default).
    label_fontsize : float, optional
        Font size for cell labels.  Defaults to the annotation size of the style, else ``8``.
    label_color : str, optional
        Text color for cell labels.  Defaults to the text color of the style, else black.
    label_location : str
        Where to place labels within each cell.  Default ``"centroid"`` (the
        geometric centroid).  Other options are ``"representative"`` (a
        representative point guaranteed to be inside the cell), or ``"generator"``
        (the Voronoi cell generator point).
    ax : matplotlib Axes or None
        Axes to draw on.  A new figure is created if ``None``.
    projection : "auto", None or CRS, optional
        Coordinates of the axes. ``"auto"`` (default) is an equal-area projection: the one the result was computed
        in, or Equal Earth for a result computed on the sphere. None is the coordinate system of the input. Areas
        are proportional on screen only in an equal-area system.
    **kwargs
        Passed to ``GeoDataFrame.plot()``.

    Returns
    -------
    VoronoiPlotResult
        Dataclass with ``ax`` and ``collections``.
    """
    import geopandas as gpd
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from shapely.geometry import Point

    from .result import VoronoiPlotResult

    st = resolve_style(style)
    with st.rc_context():
        if ax is None:
            _, ax = plt.subplots()
        else:
            st.apply_axes(ax)

        source_crs, view = result._view(projection)
        cells = result._view_geometries(np.asarray(result.cells, dtype=object), projection)
        gdf_cells = gpd.GeoDataFrame(
            {"_idx": np.arange(len(cells))},
            geometry=list(cells),
            crs=view if view is not None else (result._source_gdf.crs if result._source_gdf is not None else None),
        )

        kind, fill = _resolve_fill(facecolor, result)
        column_values = result._source_gdf[fill].values if kind == "column" else None  # type: ignore[index]
        gdf_cells, fill_plan, default_cmap, force_categorical = _fill_of(
            gdf_cells, kind, fill, result.area_errors, column_values, categorical, center
        )
        draw_kwargs = dict(kwargs)
        if not show_edges:
            draw_kwargs.setdefault("edgecolor", "none")
            draw_kwargs.setdefault("linewidth", 0)
        plot_fill(
            ax,
            gdf_cells,
            fill_plan,
            st,
            cmap=cmap,
            default_cmap=default_cmap,
            norm=norm,
            center=center,
            legend=legend,
            legend_kwargs=legend_kwargs,
            legend_label=legend_label,
            categorical=True if force_categorical else categorical,
            edge_default="black",
            linewidth_default=0.4,
            kwargs=draw_kwargs,
        )
        if label_fontsize is None:
            label_fontsize = st.annotation_size or 8
        if label_color is None:
            label_color = mpl.rcParams["text.color"]

        if labels is not None and labels is not False:
            if labels is True:
                label_texts = (
                    [str(x) for x in result._source_gdf.index]
                    if result._source_gdf is not None
                    else [str(i) for i in range(len(result.cells))]
                )
            elif isinstance(labels, str):
                if result._source_gdf is None or labels not in result._source_gdf.columns:
                    raise ValueError(f"labels column {labels!r} not found in source GeoDataFrame.")
                label_texts = [str(x) for x in result._source_gdf[labels]]
            else:
                label_texts = [str(x) for x in labels]
            for idx, (cell, txt) in enumerate(zip(cells, label_texts, strict=False)):
                if label_location != "generator" and cell.is_empty:  # behind the horizon of an orthographic view
                    continue
                pt: tuple | np.ndarray
                if label_location == "centroid":
                    pt = (cell.centroid.x, cell.centroid.y)
                elif label_location == "representative":
                    _rp = cell.representative_point()
                    pt = (_rp.x, _rp.y)
                elif label_location == "generator":
                    pt = result.positions[idx, :]
                    if view is not None and view != source_crs:
                        point = gpd.GeoSeries([Point(pt)], crs=source_crs).to_crs(view).iloc[0]
                        pt = (point.x, point.y)
                if not np.isfinite(pt).all():
                    continue
                ax.annotate(
                    txt,
                    xy=pt,  # type: ignore[arg-type]
                    ha="center",
                    va="center",
                    fontsize=label_fontsize,
                    color=label_color,
                )

        ax.set_axis_off()
    return VoronoiPlotResult(ax=ax, collections=list(ax.collections), projection=view)


# ---------------------------------------------------------------------------
# plot_comparison
# ---------------------------------------------------------------------------


@deprecated_params(facecolor="column")
def plot_comparison(
    gdf: gpd.GeoDataFrame,
    result: VoronoiCartogram,
    *,
    facecolor: Any = None,
    cmap: Any = None,
    axes: Any | None = None,
    figsize: tuple[float, float] = (14, 6),
    title: str | None = None,
    norm: Any = None,
    center: float | None = None,
    categorical: bool | None = None,
    style: Any = None,
    projection: Any = "auto",
) -> VoronoiPlotResult:
    """Side-by-side comparison of original geometries vs Voronoi cells.

    Parameters
    ----------
    gdf : GeoDataFrame
        Original input geometries.
    result : VoronoiCartogram
        The cartogram to compare against.
    facecolor : str, array-like, or None
        Fill on both panels, resolved as in :func:`plot_cartogram`.  ``None``
        uses categorical index coloring.
    cmap : str, Colormap, dict, or None
        Colormap of the data, as in :func:`plot_cartogram`.
    axes : sequence of two Axes, or None
        Existing axes to draw on.  A new ``(1, 2)`` figure is created when
        ``None``.
    figsize : tuple of float
        Figure size when ``axes`` is ``None``.
    title : str or None
        Figure suptitle.  Defaults to ``"Original vs Voronoi Cartogram"``.
    norm : Normalize, {"linear", "sqrt", "log", "auto"}, optional
        Normalization of continuous data, as in :func:`plot_cartogram`.
    center : float, optional
        Treat the data as diverging around this value.
    categorical : bool, optional
        Force (True) or prevent (False) the categorical treatment of the data.
    style : PlotStyle or str, optional
        Style of the plot (default: the style of the block or session, else ``"default"``).
    projection : "auto", None or CRS, optional
        Coordinates of the axes. ``"auto"`` (default) is an equal-area projection: the one the result was computed
        in, or Equal Earth for a result computed on the sphere. None is the coordinate system of the input. Areas
        are proportional on screen only in an equal-area system.

    Returns
    -------
    VoronoiPlotResult
        ``ax`` is a tuple ``(ax_original, ax_cartogram)``.
    """
    import matplotlib.pyplot as plt

    from carto_flow.geo_utils.view import view_frame

    from .result import VoronoiPlotResult

    st = resolve_style(style)
    with st.rc_context():
        if axes is not None:
            ax_orig, ax_cart = next(iter(axes)), list(axes)[1]
            st.apply_axes(ax_orig)
            st.apply_axes(ax_cart)
        else:
            _, (ax_orig, ax_cart) = plt.subplots(1, 2, figsize=figsize)

        view = result._view(projection)[1]
        gdf = view_frame(gdf, view)

        kind, fill = _resolve_fill(facecolor, result, stacklevel=3)
        column_values = gdf[fill].values if kind == "column" else None
        gdf_plot, fill_plan, default_cmap, force_categorical = _fill_of(
            gdf, kind, fill, result.area_errors, column_values, categorical, center
        )
        plot_fill(
            ax_orig,
            gdf_plot,
            fill_plan,
            st,
            cmap=cmap,
            default_cmap=default_cmap,
            norm=norm,
            center=center,
            legend=False,
            legend_kwargs=None,
            legend_label=None,
            categorical=True if force_categorical else categorical,
            edge_default="black",
            linewidth_default=0.4,
            kwargs={},
        )

        ax_orig.set_title("Original", fontsize=10)
        ax_orig.set_axis_off()
        ax_orig.set_aspect("equal")

        plot_cartogram(
            result,
            facecolor=facecolor,
            cmap=cmap,
            ax=ax_cart,
            norm=norm,
            center=center,
            categorical=categorical,
            style=st,
            projection=projection,
        )
        ax_cart.set_title("Voronoi Cartogram", fontsize=10)
        ax_cart.set_aspect("equal")

        if title is None:
            title = "Original vs Voronoi Cartogram"
        ax_orig.figure.suptitle(title, fontsize=12)

    return VoronoiPlotResult(ax=(ax_orig, ax_cart), collections=list(ax_cart.collections), projection=view)


# ---------------------------------------------------------------------------
# plot_convergence
# ---------------------------------------------------------------------------


@styled
def plot_convergence(
    result: VoronoiCartogram,
    *,
    ax: Any | None = None,
    figsize: tuple[float, float] = (7, 3),
    title: str = "Lloyd relaxation convergence",
    log_scale: bool = True,
) -> VoronoiPlotResult:
    """Plot the largest step of each Lloyd iteration.

    Parameters
    ----------
    result : VoronoiCartogram
        The cartogram whose :attr:`~VoronoiCartogram.convergence_history`
        is plotted.
    ax : matplotlib Axes or None
        Axes to draw on.  A new figure is created if ``None``.
    figsize : tuple of float
        Figure size when ``ax`` is ``None``.
    title : str
        Axis title.
    log_scale : bool
        Use a log scale on the y-axis.  Default ``True``.

    Returns
    -------
    VoronoiPlotResult
        Dataclass with ``ax`` and ``collections``.
    """
    import matplotlib.pyplot as plt

    from .result import VoronoiPlotResult

    if ax is None:
        _, ax = plt.subplots(figsize=figsize)

    st = resolve_style()
    history = result.convergence_history
    iters = list(range(1, len(history) + 1))
    ax.plot(iters, history, color=st.pick("series_color", "#2c7bb6"), linewidth=1.5)
    ax.set_xlabel("Iteration", fontsize=9)
    ax.set_ylabel("Largest step", fontsize=9)
    ax.set_title(title, fontsize=10)
    if log_scale and any(step > 0 for step in history):
        ax.set_yscale("log")
    ax.grid(True, linewidth=0.4, alpha=0.5)

    # Annotate final value
    if history:
        ax.axhline(history[-1], color=st.pick("accent_color", "#e74c3c"), linewidth=0.8, linestyle="--", alpha=0.7)
        ax.text(
            iters[-1],
            history[-1],
            f"  {history[-1]:.3g}",
            va="bottom",
            ha="left",
            fontsize=8,
            color=st.pick("accent_color", "#e74c3c"),
        )

    # Mark convergence point if converged before n_iter
    metrics = result.metrics
    if metrics.get("converged") and len(history) < metrics.get("n_iterations", len(history)) + 1:
        ax.axvline(len(history), color=st.pick("positive_color", "#27ae60"), linewidth=0.8, linestyle=":", alpha=0.7)

    return VoronoiPlotResult(ax=ax, collections=list(ax.collections))


# ---------------------------------------------------------------------------
# plot_displacement
# ---------------------------------------------------------------------------


@deprecated_params(
    geometry_kwargs="geometry_style",
    adjacency_kwargs="adjacency_style",
    centroid_kwargs="centroid_style",
    position_kwargs="position_style",
    displacement_kwargs="displacement_style",
)
@styled
def plot_displacement(
    result: VoronoiCartogram,
    *,
    state: str = "final",
    show_geometries: bool = True,
    show_centroids: bool = True,
    show_adjacency: bool = True,
    show_positions: bool = False,
    show_displacement: bool = True,
    legend: bool = True,
    geometry_kwargs: dict | None = None,
    adjacency_kwargs: dict | None = None,
    centroid_kwargs: dict | None = None,
    position_kwargs: dict | None = None,
    displacement_kwargs: dict | None = None,
    norm: Any = None,
    ax: Any | None = None,
    figsize: tuple[float, float] = (10, 8),
    title: str = "Voronoi cartogram — centroid redistribution",
) -> VoronoiPlotResult:
    """Plot centroids and displacement arrows on a single axis.

    Parameters
    ----------
    result : VoronoiCartogram
        The cartogram to visualize.
    state : {"original", "final"}
        Which state to visualize.  ``"original"`` draws the source
        geometries and their centroids; ``"final"`` (default) draws the
        Voronoi cells and their centroids.  Displacement arrows always run
        original → final regardless of this setting.
    show_geometries : bool
        Draw geometry polygons behind the centroid scatter.  Default ``True``.
    show_centroids : bool
        Draw centroid scatter markers.  Default ``True``.
    show_adjacency : bool
        Draw adjacency graph edges.  Default ``True``.
    show_positions : bool
        Also scatter ``result.positions`` (the Lloyd generator points) as a
        secondary marker (only used when ``state="final"``).  Default ``False``.
    show_displacement : bool
        Draw colored arrows from original to final cell-centroid positions.
        Default ``True``.
    legend : bool
        Show the displacement-magnitude colorbar (and any other legends).
        Default ``True``.
    geometry_kwargs : dict or None
        Styling for geometry polygons, merged over defaults (the colors of ``style="classic"``)
        ``{"facecolor": "#e8eef4", "edgecolor": "#9aafc4", "linewidth": 0.4, "alpha": 0.6}``.
        All keys forwarded to ``GeoDataFrame.plot()``.

        The ``"color"`` key supports multi-type resolution:

        - ``str`` matching a column → choropleth; use ``"cmap"`` (default
          ``"Blues"``) to set the colormap.
        - any other ``str`` → solid fill color.
        - 1-D numeric array → per-geometry values mapped via ``"cmap"``.
        - list/array of color strings → per-geometry colors.
    adjacency_kwargs : dict or None
        Styling for adjacency graph edges, merged over defaults (the colors of ``style="classic"``)
        ``{"color": "#6b8fa8", "linewidth": 0.6, "alpha": 0.5, "zorder": 2}``.
        All keys forwarded to ``ax.plot()``.
    centroid_kwargs : dict or None
        Styling for centroid scatter markers, merged over defaults (the colors of ``style="classic"``)
        ``{"s": 18, "c": "#1a5276", "zorder": 3, "linewidths": 0}``.
        All keys forwarded to ``ax.scatter()``.

        The ``"c"`` (or ``"color"``) key supports the same multi-type
        resolution as ``geometry_kwargs["color"]``; use ``"cmap"`` (default
        ``"viridis"``) for column/numeric cases.
    position_kwargs : dict or None
        Styling for the ``result.positions`` generator-point overlay (only
        used when ``show_positions=True``), merged over defaults (the colors of ``style="classic"``)
        ``{"s": 14, "marker": "x", "c": "#e74c3c", "zorder": 5, "linewidths": 0.8}``.
        All keys forwarded to ``ax.scatter()``.
    displacement_kwargs : dict or None
        Styling for displacement arrows, merged over defaults
        ``{"lw": 0.9, "mutation_scale": 6, "arrowstyle": "-|>", "min_frac": 0.01}``.

        - ``"cmap"`` — arrow/colorbar colormap (default: the sequential colormap of the style, else ``"plasma"``).
        - ``"min_frac"`` — skip arrows whose magnitude is below this
          fraction of the maximum.
        - remaining keys forwarded into ``arrowprops``.
    norm : Normalize or {"linear", "sqrt", "log", "auto"}, optional
        Scale of the displacement magnitude that colors the arrows. Default: the color scale of the style, else
        linear from 0.
    ax : matplotlib Axes or None
        Axes to draw on.  A new figure is created if ``None``.
    figsize : tuple of float
        Figure size used when ``ax`` is ``None``.
    title : str
        Axis title.

    Returns
    -------
    VoronoiPlotResult
        Dataclass with ``ax`` and ``collections``.

    Raises
    ------
    RuntimeError
        If no source GeoDataFrame is stored on the result.
    ValueError
        If ``state`` is not ``"original"`` or ``"final"``.
    """
    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt

    from carto_flow.geo_utils.adjacency import contact_tolerance, find_bordering_pairs

    from .result import VoronoiPlotResult

    if result._source_gdf is None:
        raise RuntimeError("No source GeoDataFrame stored; cannot plot displacement.")
    if state not in ("original", "final"):
        raise ValueError(f"state must be 'original' or 'final', got {state!r}")

    # --- resolve style dicts -------------------------------------------------
    def _norm_scatter(user: dict | None) -> dict:
        """Normalize 'color' → 'c' so scatter never receives both."""
        d = dict(user or {})
        if "color" in d:
            d.setdefault("c", d.pop("color"))
        return d

    st = resolve_style()
    geo_kw: dict = {
        "facecolor": st.pick("reference_facecolor", "#e8eef4"),
        "edgecolor": st.rc.get("axes.edgecolor", "#9aafc4"),
        "linewidth": 0.4,
        "alpha": 0.6,
        **(geometry_kwargs or {}),
    }
    adj_kw: dict = {
        "color": st.rc.get("axes.edgecolor", "#6b8fa8"),
        "linewidth": 0.6,
        "alpha": 0.5,
        "zorder": 2,
        **(adjacency_kwargs or {}),
    }
    cen_kw: dict = {
        "s": 18,
        "c": st.pick("series_color", "#1a5276"),
        "zorder": 3,
        "linewidths": 0,
        **_norm_scatter(centroid_kwargs),
    }
    pos_kw: dict = {
        "s": 14,
        "marker": "x",
        "c": st.pick("accent_color", "#e74c3c"),
        "zorder": 5,
        "linewidths": 0.8,
        **_norm_scatter(position_kwargs),
    }
    disp_kw: dict = {
        "lw": 0.9,
        "mutation_scale": 6,
        "arrowstyle": "-|>",
        "min_frac": 0.01,
        **(displacement_kwargs or {}),
    }

    # --- helpers -------------------------------------------------------------
    def _is_column(val: Any) -> bool:
        return (
            isinstance(val, str) and val in result._source_gdf.columns  # type: ignore[union-attr]
        )

    def _is_numeric_array(val: Any) -> bool:
        return not isinstance(val, str) and np.issubdtype(np.asarray(val).dtype, np.number)

    def _resolve_c_for_scatter(kw: dict) -> dict:
        """Resolve 'c' column/array/color and return scatter kwargs."""
        out = dict(kw)
        c_val = out.get("c")
        cmap_val = out.pop("cmap", "viridis")
        if _is_column(c_val):
            vals: Any = result._source_gdf[c_val].values  # type: ignore[index]
            if not np.issubdtype(np.asarray(vals).dtype, np.number):
                _, vals = np.unique(vals, return_inverse=True)
                vals = vals.astype(float)
            out["c"] = vals
            out["cmap"] = cmap_val
        elif _is_numeric_array(c_val):
            out["c"] = np.asarray(c_val, dtype=float)
            out["cmap"] = cmap_val
        elif c_val is not None and not isinstance(c_val, str):
            # list/array of color strings
            out["c"] = list(c_val)
        # else: plain color string or None — pass through as-is
        return out

    # --- geometry color resolution ------------------------------------------
    geo_color_val = geo_kw.pop("color", None)
    geo_cmap_val = geo_kw.pop("cmap", "Blues")

    geo_col_values: np.ndarray | None = None
    if _is_column(geo_color_val):
        geo_col_values = result._source_gdf[geo_color_val].values

    # --- main data -----------------------------------------------------------
    geometries = list(result._source_gdf.geometry)
    old_pos = np.array([[g.centroid.x, g.centroid.y] for g in geometries], dtype=np.float64)
    cell_centroids = np.array([[c.centroid.x, c.centroid.y] for c in result.cells], dtype=np.float64)
    tolerance = contact_tolerance(geometries)
    edges = (
        [(int(a), int(b)) for a, b, _ in find_bordering_pairs(geometries, buffer=tolerance, min_length=tolerance)]
        if show_adjacency
        else []
    )
    displacement = cell_centroids - old_pos
    disp_mag = np.linalg.norm(displacement, axis=1)

    cen_scatter_kw = _resolve_c_for_scatter(cen_kw)

    # --- axis ----------------------------------------------------------------
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)

    # --- choose data for the selected state ----------------------------------
    gdf_cells = result.to_geodataframe()
    if state == "original":
        panel_gdf = result._source_gdf
        positions = old_pos
    else:
        panel_gdf = gdf_cells
        positions = cell_centroids

    # --- geometry layer ------------------------------------------------------
    if show_geometries:
        if geo_color_val is None:
            panel_gdf.plot(ax=ax, **geo_kw)
        elif geo_col_values is not None:
            tmp = panel_gdf.copy()
            tmp["_gc"] = geo_col_values
            tmp.plot(ax=ax, column="_gc", cmap=geo_cmap_val, **geo_kw)
        elif _is_numeric_array(geo_color_val):
            tmp = panel_gdf.copy()
            tmp["_gc"] = np.asarray(geo_color_val, dtype=float)
            tmp.plot(ax=ax, column="_gc", cmap=geo_cmap_val, **geo_kw)
        elif isinstance(geo_color_val, str):
            panel_gdf.plot(ax=ax, color=geo_color_val, **geo_kw)
        else:
            panel_gdf.plot(ax=ax, color=list(geo_color_val), **geo_kw)

    # --- adjacency layer -----------------------------------------------------
    if show_adjacency:
        for i, j in edges:
            ax.plot(
                [positions[i, 0], positions[j, 0]],
                [positions[i, 1], positions[j, 1]],
                **adj_kw,
            )

    # --- centroid scatter ----------------------------------------------------
    if show_centroids:
        ax.scatter(positions[:, 0], positions[:, 1], **cen_scatter_kw)

    # --- generator-point overlay (final state only) --------------------------
    if show_positions and state == "final":
        ax.scatter(result.positions[:, 0], result.positions[:, 1], **pos_kw)

    # --- displacement arrows -------------------------------------------------
    if show_displacement:
        min_frac = disp_kw.pop("min_frac", 0.01)
        disp_cmap = plt.get_cmap(disp_kw.pop("cmap", None) or st.colormap("sequential") or "plasma")
        arrow_kw = disp_kw

        max_mag = disp_mag.max() or 1.0
        shown = disp_mag >= max_mag * min_frac
        if isinstance(norm, mcolors.Normalize):
            mag_norm = norm
        elif norm is None and st.color_scale is None:
            mag_norm = mcolors.Normalize(vmin=0, vmax=max_mag)
        else:
            # the scale is spread over the arrows that are drawn
            mag_norm = st.norm(disp_mag[shown], "sequential", scale=norm)
        for i in range(len(geometries)):
            if disp_mag[i] < max_mag * min_frac:
                continue
            ax.annotate(
                "",
                xy=(cell_centroids[i, 0], cell_centroids[i, 1]),
                xytext=(old_pos[i, 0], old_pos[i, 1]),
                arrowprops={"color": disp_cmap(mag_norm(disp_mag[i])), **arrow_kw},
                zorder=4,
            )
        if legend:
            cbar = st.add_colorbar(ax.figure, ax, disp_cmap, mag_norm, None, fraction=0.03, pad=0.02)
            cbar.set_label("Displacement magnitude", fontsize=9)

    ax.set_title(title, fontsize=11)
    ax.set_aspect("equal")
    ax.axis("off")
    return VoronoiPlotResult(ax=ax, collections=list(ax.collections))


# ---------------------------------------------------------------------------
# _plot_topology_issues  (internal helper)
# ---------------------------------------------------------------------------


def _plot_topology_issues(
    analysis: TopologyAnalysis,
    cartogram: VoronoiCartogram,
    ax: Any,
    *,
    show_base: bool = True,
    show_contiguity: bool = True,
    show_adjacency: bool = True,
    show_orientation: bool = True,
) -> None:
    """Draw topology-issue layers onto *ax* (no axis formatting)."""
    import geopandas as gpd
    import matplotlib.colors as mcolors
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt

    st = resolve_style()
    accent = st.pick("accent_color", "#e74c3c")
    highlight = st.pick("highlight_color", "#e67e00")
    cells = list(cartogram.cells)
    n = len(cells)
    labels = list(cartogram._source_gdf.index) if cartogram._source_gdf is not None else list(range(n))
    label_to_idx = {lbl: i for i, lbl in enumerate(labels)}

    # --- 1. Base cells (optional — skip when overlaying on an existing plot) ---
    if show_base:
        gdf_base = gpd.GeoDataFrame(geometry=cells, crs=getattr(cartogram._source_gdf, "crs", None))
        gdf_base.plot(
            ax=ax,
            facecolor=st.pick("reference_facecolor", "#f0f0f0"),
            edgecolor=st.rc.get("axes.edgecolor", "#888888"),
            linewidth=0.4,
            zorder=1,
        )

    legend_handles: list[Any] = []

    # --- 2. Satellite cells (contiguity) ---
    if show_contiguity and analysis.discontiguous_groups:
        sat_labels: set = set()
        for _grp, lbl_list in analysis.discontiguous_groups:
            sat_labels.update(lbl_list)
        sat_idx = [label_to_idx[lbl] for lbl in sat_labels if lbl in label_to_idx]
        if sat_idx:
            sat_geoms = [cells[i] for i in sat_idx]
            gdf_sat = gpd.GeoDataFrame(
                geometry=sat_geoms,
                crs=getattr(cartogram._source_gdf, "crs", None),
            )
            gdf_sat.plot(
                ax=ax,
                facecolor="none",
                edgecolor=highlight,
                linewidth=1.5,
                zorder=2,
            )
            cx = [cells[i].centroid.x for i in sat_idx]
            cy = [cells[i].centroid.y for i in sat_idx]
            ax.scatter(cx, cy, s=12, c=highlight, marker="s", zorder=6, linewidths=0)
            legend_handles.append(
                mpatches.Patch(
                    facecolor="none",
                    edgecolor=highlight,
                    linewidth=1.5,
                    label=f"Satellite cells ({len(sat_idx)})",
                )
            )

    need_cell_xy = (show_adjacency and bool(analysis.violated_adjacency)) or (
        show_orientation and bool(analysis.misaligned_orientation)
    )
    if need_cell_xy:
        cell_xy = {i: (cells[i].centroid.x, cells[i].centroid.y) for i in range(n)}

    # --- 3. Violated adjacency ---
    if show_adjacency and analysis.violated_adjacency:
        from matplotlib.collections import LineCollection
        from matplotlib.lines import Line2D

        segments = [
            [cell_xy[label_to_idx[li]], cell_xy[label_to_idx[lj]]]
            for li, lj in analysis.violated_adjacency
            if li in label_to_idx and lj in label_to_idx
        ]
        if segments:
            lc = LineCollection(
                segments,
                colors=accent,
                linewidths=1.0,
                linestyles="--",
                alpha=0.8,
                zorder=3,
            )
            ax.add_collection(lc)
            pts = np.array([p for seg in segments for p in seg])
            ax.scatter(pts[:, 0], pts[:, 1], s=8, c=accent, zorder=3, linewidths=0)
        legend_handles.append(
            Line2D(
                [0],
                [0],
                color=accent,
                linewidth=1.2,
                linestyle="--",
                label=f"Violated adjacency ({len(analysis.violated_adjacency)}/{analysis.n_adjacency_pairs})",
            )
        )

    # --- 4. Misaligned orientation ---
    if show_orientation and analysis.misaligned_orientation:
        norm = mcolors.Normalize(vmin=-1.0, vmax=0.0)
        cmap = plt.get_cmap("RdYlGn_r")
        X, Y, U, V, C = [], [], [], [], []
        for li, lj, cos_val in analysis.misaligned_orientation:
            if li not in label_to_idx or lj not in label_to_idx:
                continue
            xi, yi = cell_xy[label_to_idx[li]]
            xj, yj = cell_xy[label_to_idx[lj]]
            X.append(xi)
            Y.append(yi)
            U.append(xj - xi)
            V.append(yj - yi)
            C.append(norm(cos_val))
        if X:
            ax.quiver(
                X,
                Y,
                U,
                V,
                color=cmap(np.array(C)),
                angles="xy",
                scale_units="xy",
                scale=1,
                width=0.003,
                headwidth=4,
                headlength=5,
                zorder=4,
            )
        # Colorbar
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        cbar = ax.figure.colorbar(sm, ax=ax, fraction=0.025, pad=0.02)
        cbar.set_label("Orientation cosine", fontsize=8)
        cbar.ax.tick_params(labelsize=7)
        legend_handles.append(
            mpatches.Patch(
                facecolor=cmap(0.5),
                alpha=0.8,
                label=f"Misaligned orientation ({len(analysis.misaligned_orientation)})",
            )
        )

    if legend_handles:
        ax.legend(handles=legend_handles, fontsize=8, loc="best", framealpha=0.8)


# ---------------------------------------------------------------------------
# plot_topology
# ---------------------------------------------------------------------------


@styled
def plot_topology(
    analysis: TopologyAnalysis,
    cartogram: VoronoiCartogram,
    *,
    show_base: bool | None = None,
    show_contiguity: bool = True,
    show_adjacency: bool = True,
    show_orientation: bool = True,
    ax: Any | None = None,
    figsize: tuple[float, float] = (10, 8),
    title: str = "Topology Analysis",
) -> VoronoiPlotResult:
    """Plot topology issues overlaid on the Voronoi cells.

    Parameters
    ----------
    analysis : TopologyAnalysis
        The analysis result to visualize.
    cartogram : VoronoiCartogram
        The cartogram whose cells provide the spatial context.
    show_base : bool or None
        Draw all cells as a gray background layer.  ``None`` (default) draws
        the base only when *ax* is ``None`` (i.e. a new figure is created);
        when an existing *ax* is supplied the base is skipped so that any
        prior plot on that axis is not hidden.  Pass ``True`` or ``False`` to
        override the automatic behavior.
    show_contiguity : bool
        Highlight satellite cells (stage 1 issues).  Default ``True``.
    show_adjacency : bool
        Draw lines between centroids of violated adjacency pairs (stage 2
        issues).  Default ``True``.
    show_orientation : bool
        Draw arrows for misaligned Voronoi-adjacent pairs (stage 3 issues).
        Default ``True``.
    ax : matplotlib Axes or None
        Axes to draw on.  A new figure is created if ``None``.
    figsize : tuple of float
        Figure size when ``ax`` is ``None``.
    title : str
        Axis title.

    Returns
    -------
    VoronoiPlotResult
        Dataclass with ``ax`` and ``collections``.
    """
    import matplotlib.pyplot as plt

    from .result import VoronoiPlotResult

    if ax is None:
        _, ax = plt.subplots(figsize=figsize)

    if show_base is None:
        show_base = ax is None or len(ax.collections) == 0

    _plot_topology_issues(
        analysis,
        cartogram,
        ax,
        show_base=show_base,
        show_contiguity=show_contiguity,
        show_adjacency=show_adjacency,
        show_orientation=show_orientation,
    )
    ax.set_title(title, fontsize=11)
    ax.set_aspect("equal")
    ax.axis("off")
    return VoronoiPlotResult(ax=ax, collections=list(ax.collections))


# ---------------------------------------------------------------------------
# plot_topology_repair
# ---------------------------------------------------------------------------


@styled
def plot_topology_repair(
    report: TopologyRepairReport,
    *,
    show_base: bool | None = None,
    show_issues: bool = True,
    show_reassigned: bool = True,
    axes: Any | None = None,
    figsize: tuple[float, float] = (16, 8),
    title: str | None = None,
) -> VoronoiPlotResult:
    """Plot a before/after comparison of the topology repair.

    Parameters
    ----------
    report : TopologyRepairReport
        The repair report to visualize.
    show_base : bool or None
        Draw all cells as a gray background layer in each panel.  ``None``
        (default) draws the base only when *axes* is ``None`` (new figure);
        when existing axes are supplied the base is skipped so prior content
        is not hidden.  Pass ``True`` or ``False`` to override.
    show_issues : bool
        Overlay topology-issue highlights (satellite cells, violated
        adjacency lines, misaligned orientation arrows) on both panels.
        Default ``True``.
    show_reassigned : bool
        Highlight reassigned cells in the *after* panel with a thick green
        border.  Default ``True``.
    axes : sequence of two Axes, or None
        Existing axes to draw on.  A new ``(1, 2)`` figure is created when
        ``None``.
    figsize : tuple of float
        Figure size when ``axes`` is ``None``.  Default ``(16, 8)``.
    title : str or None
        Figure suptitle.  Defaults to
        ``"Topology Repair — {stages_run}"``.

    Returns
    -------
    VoronoiPlotResult
        ``ax`` is a tuple ``(ax_before, ax_after)``.

    Notes
    -----
    When :attr:`~TopologyRepairReport._original_cartogram` is ``None``
    (e.g., the report was reconstructed from disk), only the *after* panel
    is rendered and a ``UserWarning`` is emitted.
    """
    import warnings

    import geopandas as gpd
    import matplotlib.pyplot as plt

    from .result import VoronoiPlotResult

    # ---- axis setup ----
    only_after = report._original_cartogram is None
    if only_after:
        warnings.warn(
            "TopologyRepairReport._original_cartogram is None — rendering only the 'after' panel.",
            UserWarning,
            stacklevel=2,
        )

    if axes is not None:
        ax_sequence = list(axes)
        if only_after:
            ax_after = ax_sequence[0]
            ax_before = None
        else:
            ax_before, ax_after = ax_sequence[0], ax_sequence[1]
        fig = ax_after.figure
    else:
        if only_after:
            fig, ax_after = plt.subplots(figsize=(figsize[0] // 2, figsize[1]))
            ax_before = None
        else:
            fig, (ax_before, ax_after) = plt.subplots(1, 2, figsize=figsize)

    if show_base is None:
        show_base = axes is None

    st = resolve_style()
    positive = st.pick("positive_color", "#27ae60")

    # ---- helper: draw base cells ----
    def _draw_base(cartogram: VoronoiCartogram, ax: Any) -> None:
        cells = list(cartogram.cells)
        crs = getattr(getattr(cartogram, "_source_gdf", None), "crs", None)
        gdf_base = gpd.GeoDataFrame(geometry=cells, crs=crs)
        gdf_base.plot(
            ax=ax,
            facecolor=st.pick("reference_facecolor", "#f0f0f0"),
            edgecolor=st.rc.get("axes.edgecolor", "#888888"),
            linewidth=0.4,
            zorder=1,
        )

    # ---- left panel: before ----
    if ax_before is not None:
        _orig_cart = cast("VoronoiCartogram", report._original_cartogram)  # not None when ax_before is not None
        if show_base:
            _draw_base(_orig_cart, ax_before)
        if show_issues:
            _plot_topology_issues(
                report.before,
                _orig_cart,
                ax_before,
                show_base=False,
                show_contiguity=True,
                show_adjacency=True,
                show_orientation=True,
            )
        n_before = (
            report.before.n_discontiguous_groups
            + report.before.n_violated_adjacency
            + report.before.n_misaligned_orientation
        )
        ax_before.set_title(f"Before — {n_before} issue(s)", fontsize=10)
        ax_before.set_aspect("equal")
        ax_before.axis("off")

    # ---- right panel: after ----
    if show_base:
        _draw_base(report.cartogram, ax_after)
    if show_issues:
        _plot_topology_issues(
            report.after,
            report.cartogram,
            ax_after,
            show_base=False,
            show_contiguity=True,
            show_adjacency=True,
            show_orientation=True,
        )
    if show_reassigned and report.reassigned:
        cells_after = list(report.cartogram.cells)
        labels_after = (
            list(report.cartogram._source_gdf.index)
            if report.cartogram._source_gdf is not None
            else list(range(len(cells_after)))
        )
        label_to_idx_after = {lbl: i for i, lbl in enumerate(labels_after)}
        reassigned_idx = [label_to_idx_after[lbl] for lbl in report.reassigned if lbl in label_to_idx_after]
        if reassigned_idx:
            crs = getattr(getattr(report.cartogram, "_source_gdf", None), "crs", None)
            gdf_reassigned = gpd.GeoDataFrame(geometry=[cells_after[i] for i in reassigned_idx], crs=crs)
            gdf_reassigned.plot(
                ax=ax_after,
                facecolor="none",
                edgecolor=positive,
                linewidth=2.0,
                zorder=5,
            )
            from matplotlib.lines import Line2D

            handle = Line2D(
                [0],
                [0],
                color=positive,
                linewidth=2.0,
                label=f"Reassigned ({len(reassigned_idx)})",
            )
            existing = ax_after.get_legend()
            handles = list(existing.legend_handles) if existing else []
            handles.append(handle)
            ax_after.legend(handles=handles, fontsize=8, loc="best", framealpha=0.8)

    n_after = (
        report.after.n_discontiguous_groups + report.after.n_violated_adjacency + report.after.n_misaligned_orientation
    )
    ax_after.set_title(f"After — {n_after} issue(s)", fontsize=10)
    ax_after.set_aspect("equal")
    ax_after.axis("off")

    # ---- suptitle ----
    if title is None:
        stages = ", ".join(report.stages_run) if report.stages_run else "none"
        title = f"Topology Repair — {stages}"
    fig.suptitle(title, fontsize=12)

    ax_result = ax_after if only_after else (ax_before, ax_after)
    return VoronoiPlotResult(ax=ax_result, collections=list(ax_after.collections))


# ---------------------------------------------------------------------------
# plot_compactness
# ---------------------------------------------------------------------------


def plot_compactness(
    cartogram: VoronoiCartogram,
    group_by: str,
    *,
    normalize: bool = True,
    cmap: Any = None,
    show_centroids: bool = True,
    show_edges: bool = True,
    legend: bool = True,
    ax: Any | None = None,
    figsize: tuple[float, float] = (10, 8),
    title: str = "Compactness",
    norm: Any = None,
    style: Any = None,
) -> VoronoiPlotResult:
    """Plot per-cell inertia — the compactness measure used by topology repair.

    For each district *d* in group *g* the inertia is
    ``||cell_centroid[d] - group_centroid[g]||²``, matching the internal
    measure used by ``_repair_compactness``.  By default the value is
    normalized within each group (divided by the group mean) so that cells
    in different-sized groups can be compared on the same scale: values above
    1 are outliers relative to their group, values below 1 are compact.

    Parameters
    ----------
    cartogram : VoronoiCartogram
        The cartogram to analyze.
    group_by : str
        Column in the source GeoDataFrame identifying groups (same argument
        as ``repair_topology``).
    normalize : bool
        Divide each cell's inertia by the group mean.  Default ``True``.
    cmap : str or Colormap, optional
        Colormap of the inertia.  Defaults to the sequential palette of the style, else ``"YlOrRd"``.
    show_centroids : bool
        Overlay group centroids as small black markers.  Default ``True``.
    show_edges : bool
        Draw cell borders.  Default ``True``.
    legend : bool
        Show a colorbar.  Default ``True``.
    ax : matplotlib Axes or None
        Axes to draw on.  A new figure is created if ``None``.
    figsize : tuple of float
        Figure size when ``ax`` is ``None``.
    title : str
        Axis title.
    norm : Normalize, {"linear", "sqrt", "log", "auto"}, optional
        Normalization of the inertia: an instance, or the scale of the style's normalization.
    style : PlotStyle or str, optional
        Style of the plot (default: the style of the block or session, else ``"default"``).

    Returns
    -------
    VoronoiPlotResult
        Dataclass with ``ax`` and ``collections``.
    """

    if cartogram._source_gdf is None or group_by not in cartogram._source_gdf.columns:
        raise ValueError(f"group_by column {group_by!r} not found in source GeoDataFrame.")

    st = resolve_style(style)
    with st.rc_context():
        return _plot_compactness(
            cartogram, group_by, normalize, cmap, show_centroids, show_edges, legend, ax, figsize, title, norm, st
        )


def _plot_compactness(
    cartogram: VoronoiCartogram,
    group_by: str,
    normalize: bool,
    cmap: Any,
    show_centroids: bool,
    show_edges: bool,
    legend: bool,
    ax: Any,
    figsize: tuple[float, float],
    title: str,
    norm: Any,
    st: Any,
) -> VoronoiPlotResult:
    import geopandas as gpd
    import matplotlib.pyplot as plt

    from .result import VoronoiPlotResult

    source = cartogram._source_gdf
    if source is None:
        raise ValueError("The cartogram has no source GeoDataFrame.")

    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    else:
        st.apply_axes(ax)

    cells = list(cartogram.cells)
    n = len(cells)
    cell_xy = np.array([[c.centroid.x, c.centroid.y] for c in cells])
    group_labels = list(source[group_by])

    # Build group → [district indices] mapping.
    from collections import defaultdict

    group_members: dict = defaultdict(list)
    for d, g in enumerate(group_labels):
        group_members[g].append(d)

    # Compute per-cell inertia.
    raw = np.zeros(n)
    centroids_xy: list[tuple[float, float]] = []
    for _g, members in group_members.items():
        pts = cell_xy[members]
        c_g = pts.mean(axis=0)
        centroids_xy.append((float(c_g[0]), float(c_g[1])))
        diffs = pts - c_g
        inertia = np.sum(diffs**2, axis=1)
        for i, d in enumerate(members):
            raw[d] = float(inertia[i])

    if normalize:
        score = np.zeros(n)
        for members in group_members.values():
            vals = raw[members]
            mean_val = float(vals.mean())
            if mean_val > 0:
                score[members] = vals / mean_val
            # else leave as zero (all cells at centroid)
        col_label = "Normalized inertia (relative to group mean)"
    else:
        score = raw
        col_label = "Inertia (m²)"

    gdf_cells = gpd.GeoDataFrame(
        {"_score": score},
        geometry=cells,
        crs=source.crs,
    )
    draw_kwargs: dict[str, Any] = {} if show_edges else {"edgecolor": "none", "linewidth": 0}
    plot_fill(
        ax,
        gdf_cells,
        Fill({"column": "_score"}, "sequential", "_score", col_label),
        st,
        cmap=cmap,
        default_cmap="YlOrRd",
        norm=norm,
        center=None,
        legend=legend,
        legend_kwargs={"label": col_label, "shrink": 0.6} if legend else None,
        legend_label=None,
        categorical=None,
        edge_default="black",
        linewidth_default=0.4,
        kwargs=draw_kwargs,
    )

    if show_centroids and centroids_xy:
        cx, cy = zip(*centroids_xy, strict=False)
        ax.scatter(cx, cy, s=8, c="black", zorder=5, linewidths=0)

    ax.set_title(title, fontsize=11)
    ax.set_aspect("equal")
    ax.axis("off")
    return VoronoiPlotResult(ax=ax, collections=list(ax.collections))
