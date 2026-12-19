"""
Visualization utilities for proportional_cartogram results.

Plotting utilities for visualizing partitioned geometries from shrink, split,
and partition_geometries operations.

Main Components
---------------
- plot_partitions: Plot partitioned geometries as a choropleth map

Example
-------
>>> from carto_flow.proportional_cartogram import partition_geometries
>>> from carto_flow.proportional_cartogram.visualization import plot_partitions
>>>
>>> import geopandas as gpd
>>> from shapely.geometry import box
>>> gdf = gpd.GeoDataFrame(
...     {"agriculture": [1, 2], "industry": [2, 1]},
...     geometry=[box(0, 0, 1, 1), box(1, 0, 2, 1)],
... )
>>> result = partition_geometries(gdf, ['agriculture', 'industry'], method='split', normalization='row')
>>> _ = plot_partitions(result)
"""

from __future__ import annotations

import colorsys
from typing import TYPE_CHECKING, Any

import geopandas as gpd
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize

from .._plot_params import classify_string, deprecated_palette, deprecated_params
from ..geo_utils.view import view_crs, view_frame
from ..style import resolve_style, styled

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.collections import Collection
    from matplotlib.colorbar import Colorbar
    from matplotlib.legend import Legend

    from .plot_results import PartitionsPlotResult

__all__ = ["plot_partitions"]


def _adjust_color(
    color: str | tuple,
    saturation: float | None = None,
    lightness: float | None = None,
) -> str:
    """
    Adjust saturation and/or lightness of a color.

    Parameters
    ----------
    color : str or tuple
        Color in any matplotlib-accepted format.
    saturation : float, optional
        Saturation multiplier (0-1). 0 = grayscale, 1 = original.
    lightness : float, optional
        Lightness multiplier (0-2). 0 = black, 1 = original, 2 = white.

    Returns
    -------
    str
        Hex color string.
    """
    # Convert to RGB
    rgb = mcolors.to_rgb(color)

    # Convert to HLS (hue, lightness, saturation)
    hue, lum, sat = colorsys.rgb_to_hls(*rgb)

    # Apply adjustments
    if saturation is not None:
        sat = max(0, min(1, sat * saturation))

    if lightness is not None:
        # lightness=0 → black, lightness=1 → original, lightness=2 → white
        lum = lum * lightness if lightness <= 1 else lum + (1 - lum) * (lightness - 1)
        lum = max(0, min(1, lum))

    # Convert back to RGB
    r, g, b = colorsys.hls_to_rgb(hue, lum, sat)
    return mcolors.to_hex((r, g, b))


def _get_colors_from_cmap(
    values: np.ndarray,
    cmap: Any,
    vmin: float | None = None,
    vmax: float | None = None,
    norm: Any = None,
) -> list[str]:
    """Get hex colors for values using a colormap; a ``norm`` replaces the linear normalization from vmin to vmax."""
    colormap = plt.get_cmap(cmap)
    if norm is not None:
        return [mcolors.to_hex(colormap(norm(v))) for v in values]
    if vmin is None:
        vmin = np.nanmin(values)
    if vmax is None:
        vmax = np.nanmax(values)

    # Normalize values
    normalized = (values - vmin) / (vmax - vmin) if vmax > vmin else np.zeros_like(values)

    # Get colors
    colors = [mcolors.to_hex(colormap(v)) for v in normalized]
    return colors


@deprecated_palette()
@deprecated_params(
    facecolor="color_by",
    background_facecolor="background_color",
    complement_facecolor=("complement_color_by", "complement_color"),
)
@styled
def plot_partitions(
    gdf: gpd.GeoDataFrame,
    columns: list[str] | None = None,
    # Coloring
    facecolor: str | list[str] | None = None,
    cmap: Any = None,
    vmin: float | None = None,
    vmax: float | None = None,
    # Standard styling (for highlighted partitions)
    edgecolor: str | None = None,
    linewidth: float | None = None,
    # Highlighting
    highlight: str | list[str] | None = None,
    background_alpha: float | None = None,
    background_facecolor: str | None = None,
    background_saturation: float | None = None,
    background_lightness: float | None = None,
    background_edgecolor: str | None = None,
    background_linewidth: float | None = None,
    # Complement styling
    include_complement: bool = True,
    complement_facecolor: str | None = None,
    complement_alpha: float = 1.0,
    complement_edgecolor: str | None = None,
    complement_linewidth: float | None = None,
    # General
    ax: Axes | None = None,
    legend: bool = True,
    legend_kwargs: dict | None = None,
    legend_label: str | None = None,
    norm: Any = None,
    projection: Any = "auto",
    **kwargs: Any,
) -> PartitionsPlotResult:
    """
    Plot partitioned geometries as a choropleth map.

    Takes the output of partition_geometries() and plots all partition
    geometries together, with coloring based on area, category, or data values.

    The ``style`` keyword (a ``PlotStyle`` or a registered name; default: the style of the block or session, else
    ``"default"``) sets the look of the plot.

    Parameters
    ----------
    gdf : gpd.GeoDataFrame
        Output from partition_geometries() containing geometry columns
        named ``geometry_{column}`` for each input column.
    columns : list[str], optional
        Original column names used in partition_geometries(). If None,
        auto-detects from geometry column names (geometry_* pattern).

    facecolor : str, list[str], or None, default=None
        Fill of the partitions:

        - **None** or **'area'**: Color by partition area (continuous colormap)
        - **'category'**: Color by partition category/column name (categorical)
        - a column name of ``gdf``: Color all partitions by that column
        - **list[str]**: Data column names for each partition. Length must
          match number of partitions. Single-element list colors all partitions
          by that column.
        - a color (for example ``'red'``): constant fill

        A string that is a column of ``gdf`` and also a built-in value or a color
        is read as the column, then as the built-in value, and a warning is issued.
    cmap : str, Colormap or dict[str, str], optional
        Colormap of continuous data. Defaults to the sequential palette of the style, else 'viridis'. A dict
        maps category values to colors for categorical data; categories that are not in the dict take the
        categorical colors of the style, else the colors of 'tab10'.
    vmin, vmax : float, optional
        Value range for continuous colormap normalization.

    edgecolor : str, optional
        Edge color for partition boundaries. Defaults to the edge color of the style, else 'white'.
    linewidth : float, optional
        Line width for partition boundaries. Defaults to the line width of the style, else 0.5.

    highlight : str or list[str], optional
        Partition category/categories to highlight. Other partitions are
        styled according to background_* parameters.
    background_alpha : float, optional
        Alpha (transparency) for non-highlighted partitions.
    background_facecolor : str, optional
        Fixed color for non-highlighted partitions. Overrides data coloring.
    background_saturation : float, optional
        Saturation multiplier (0-1) for non-highlighted partitions.
        0 = grayscale, 1 = original saturation.
    background_lightness : float, optional
        Lightness multiplier for non-highlighted partitions.
        0 = black, 1 = original, 2 = white.
    background_edgecolor : str, optional
        Edge color for non-highlighted partitions. Defaults to edgecolor.
    background_linewidth : float, optional
        Line width for non-highlighted partitions. Defaults to linewidth.

    include_complement : bool, default=True
        Whether to include the complement geometry (remainder) in the plot.
    complement_facecolor : str, optional
        Fill of the complement: a column of ``gdf`` colors it by that column, otherwise a color. Defaults to the
        reference fill of the style, else '#e0e0e0'.
    complement_alpha : float, default=1.0
        Alpha for complement partitions.
    complement_edgecolor : str, optional
        Edge color for complement. Defaults to ``edgecolor``.
    complement_linewidth : float, optional
        Line width for complement. Defaults to ``linewidth``.

    ax : matplotlib.axes.Axes, optional
        Axes to plot on. If None, creates a new figure.
    legend : bool, default=True
        Whether to show a legend or colorbar.
    legend_kwargs : dict, optional
        Keyword arguments of the colorbar. A ``"label"`` key sets its label.
    legend_label : str, optional
        Label of the colorbar.
    norm : Normalize, {"linear", "sqrt", "log", "auto"}, optional
        Normalization of continuous data: an instance, or the scale of the style's normalization. A ``vmin`` or
        ``vmax`` fixes a linear normalization unless a scale is named.
    projection : "auto", None or CRS, optional
        Coordinates of the axes. ``"auto"`` (default) is an equal-area projection: the one the result was computed
        in, or Equal Earth for a result computed on the sphere. None is the coordinate system of the input. Areas
        are proportional on screen only in an equal-area system.
    **kwargs
        Additional arguments passed to GeoDataFrame.plot().

    Returns
    -------
    PartitionsPlotResult
        Result with the axes and named artist references.

    Raises
    ------
    ValueError
        If color_by list length doesn't match partition count, or if
        specified columns don't exist.

    Examples
    --------
    Plot partitions colored by area:

    >>> from carto_flow.proportional_cartogram import partition_geometries
    >>> import geopandas as gpd
    >>> from shapely.geometry import box
    >>> gdf = gpd.GeoDataFrame(
    ...     {'pop_a': [1, 2], 'pop_b': [2, 1]},
    ...     geometry=[box(0, 0, 1, 1), box(1, 0, 2, 1)],
    ... )
    >>> result = partition_geometries(gdf, ['pop_a', 'pop_b'], method='split', normalization='row')
    >>> _ = plot_partitions(result)

    Plot partitions colored by category:

    >>> _ = plot_partitions(result, facecolor='category')

    Color each partition by its corresponding data column:

    >>> _ = plot_partitions(result, facecolor=['pop_a', 'pop_b'])

    Highlight specific partition with others faded:

    >>> _ = plot_partitions(result, highlight='pop_a', background_alpha=0.3)

    Highlight with desaturated background:

    >>> _ = plot_partitions(result, highlight='pop_a', background_saturation=0.2)

    Custom complement styling:

    >>> _ = plot_partitions(result, complement_facecolor='#eeeeee')
    """
    if ax is None:
        _, ax = plt.subplots(1, 1, figsize=(10, 8))

    st = resolve_style()
    edgecolor = edgecolor if edgecolor is not None else st.channel_value("edge", "white")
    linewidth = linewidth if linewidth is not None else st.channel_value("linewidth", 0.5)
    if complement_facecolor is None:
        complement_facecolor = st.reference_facecolor or "#e0e0e0"

    palette: dict[str, str] | None = None
    if isinstance(cmap, dict):
        palette, cmap = cmap, None
    cmap_given = cmap is not None

    # Resolve the fill: a built-in value, data columns or a constant color
    constant_color: str | None = None
    color_by: str | list[str]
    if facecolor is None:
        color_by = "area"
    elif isinstance(facecolor, str):
        kind = classify_string(facecolor, gdf.columns, ("area", "category"), stacklevel=3)
        if kind == "builtin":
            color_by = facecolor
        elif kind == "column":
            color_by = [facecolor]
        else:
            color_by, constant_color = "constant", facecolor
    else:
        color_by = list(facecolor)

    # The complement is colored by a column or a constant color
    complement_column: str | None = None
    complement_fill = complement_facecolor
    if classify_string(complement_facecolor, gdf.columns, stacklevel=3) == "column":
        complement_column, complement_fill = complement_facecolor, "#e0e0e0"

    # Auto-detect partition columns if not specified
    if columns is None:
        geometry_cols = [col for col in gdf.columns if col.startswith("geometry_") and col != "geometry_complement"]
        columns = [col.replace("geometry_", "") for col in geometry_cols]

    if not columns:
        raise ValueError(
            "No partition geometry columns found. Expected columns named "
            "'geometry_{name}' from partition_geometries() output."
        )

    # Build list of geometry columns (excluding complement)
    geom_columns = [f"geometry_{col}" for col in columns]

    # Validate geometry columns exist
    missing = [col for col in geom_columns if col not in gdf.columns]
    if missing:
        raise ValueError(f"Geometry columns not found: {missing}")

    # Handle color_by as list - validate length
    color_by_columns: list[str] | None = None
    if isinstance(color_by, list):
        if len(color_by) == 1:
            # Single column colors all partitions
            color_by_columns = color_by * len(columns)
        elif len(color_by) == len(columns):
            color_by_columns = color_by
        else:
            raise ValueError(
                f"color_by list length ({len(color_by)}) must match "
                f"partition count ({len(columns)}) or be 1. "
                f"Partitions: {columns}"
            )
        # Validate columns exist
        for col in color_by_columns:
            if col not in gdf.columns:
                raise ValueError(f"Color column '{col}' not found in GeoDataFrame")

    # Normalize highlight to a set
    highlight_set: set[str] | None = None
    if highlight is not None:
        highlight_set = {highlight} if isinstance(highlight, str) else set(highlight)

    # Determine if coloring is categorical
    is_categorical = False
    if color_by == "category":
        is_categorical = True
    elif color_by_columns is not None:
        # Check dtype of color columns
        dtypes = [gdf[col].dtype for col in set(color_by_columns)]
        is_categorical = all(not pd.api.types.is_numeric_dtype(dt) for dt in dtypes)

    # Set default cmap: the palette of the style, else the former default
    limits_given = (vmin, vmax)
    if cmap is None:
        cmap = (None if is_categorical else st.colormap("sequential")) or ("tab10" if is_categorical else "viridis")

    # Collect all values for consistent color scaling (continuous only)
    all_values: list[float] = []
    if color_by == "area":
        for geom_col in geom_columns:
            for geom in gdf[geom_col]:
                if geom is not None and not geom.is_empty:
                    all_values.append(geom.area)
    elif color_by_columns is not None and not is_categorical:
        for col in set(color_by_columns):
            all_values.extend(gdf[col].dropna().tolist())
        if complement_column is not None and complement_column in gdf.columns:
            all_values.extend(gdf[complement_column].dropna().tolist())

    # Compute vmin/vmax from all values if not specified
    if all_values and not is_categorical:
        if vmin is None:
            vmin = min(all_values)
        if vmax is None:
            vmax = max(all_values)
    norm_obj = (
        st.resolve_norm(norm, "sequential", np.array(all_values, dtype=float), limits=limits_given)
        if all_values and not is_categorical
        else None
    )

    # Build records for plotting
    records = []
    for idx, row in gdf.iterrows():
        for i, (col_name, geom_col) in enumerate(zip(columns, geom_columns, strict=False)):
            geom = row[geom_col]
            if geom is None or geom.is_empty:
                continue

            # Determine color value
            if color_by == "area":
                color_value = geom.area
            elif color_by == "category":
                color_value = col_name
            elif color_by_columns is not None:
                color_value = row[color_by_columns[i]]
            else:
                color_value = None

            records.append({
                "geometry": geom,
                "category": col_name,
                "color_value": color_value,
                "original_index": idx,
                "is_complement": False,
            })

    # Add complement geometries if requested
    if include_complement and "geometry_complement" in gdf.columns:
        for idx, row in gdf.iterrows():
            geom = row["geometry_complement"]
            if geom is None or geom.is_empty:
                continue

            # Determine complement color value
            if complement_column is not None and complement_column in gdf.columns:
                color_value = row[complement_column]
            else:
                color_value = None  # Will use fixed color

            records.append({
                "geometry": geom,
                "category": "complement",
                "color_value": color_value,
                "original_index": idx,
                "is_complement": True,
            })

    if not records:
        ax.set_title("No geometries to plot")
        ax.set_aspect("equal")
        from .plot_results import PartitionsPlotResult

        return PartitionsPlotResult(ax=ax, partition_collections=[], complement_collections=[])

    # Create unified GeoDataFrame
    plot_gdf = gpd.GeoDataFrame(records, crs=gdf.crs)
    view = view_crs(projection, gdf.attrs.get("projection", gdf.crs), gdf.crs)
    plot_gdf = view_frame(plot_gdf, view)

    # Pre-compute categorical color map once (avoids recomputing inside the loop)
    cat_values = plot_gdf[~plot_gdf["is_complement"]]["color_value"].unique()
    _cat_cmap_obj = plt.get_cmap(cmap)
    cat_colors_map: dict = {
        v: mcolors.to_hex(_cat_cmap_obj(i / max(len(cat_values) - 1, 1))) for i, v in enumerate(cat_values)
    }
    style_colors = st.categorical_colors(list(cat_values)) if is_categorical and not cmap_given else None
    if style_colors is not None:
        cat_colors_map = dict(zip(cat_values, style_colors, strict=True))

    # Single pass: assign color and all styling columns together
    colors = []
    alphas = []
    edge_colors = []
    line_widths = []

    for _, record in plot_gdf.iterrows():
        cat = record["category"]
        is_comp = record["is_complement"]
        cv = record["color_value"]

        # Base color
        if is_comp:
            if cv is not None and not pd.isna(cv):
                if is_categorical:
                    base_color = palette[cv] if palette and cv in palette else cat_colors_map.get(cv, complement_fill)
                else:
                    base_color = _get_colors_from_cmap(np.array([cv]), cmap, vmin, vmax, norm_obj)[0]
            else:
                base_color = complement_fill
        elif constant_color is not None:
            base_color = constant_color
        elif is_categorical:
            base_color = palette[cv] if palette and cv in palette else cat_colors_map.get(cv, "#888888")
        else:
            base_color = _get_colors_from_cmap(np.array([cv]), cmap, vmin, vmax, norm_obj)[0]

        # Final color + styling
        if is_comp:
            final_color = base_color
            alpha = complement_alpha
            ec = complement_edgecolor or edgecolor
            lw = complement_linewidth or linewidth
        elif highlight_set is not None and cat not in highlight_set:
            if background_facecolor is not None:
                final_color = background_facecolor
            elif background_saturation is not None or background_lightness is not None:
                final_color = _adjust_color(
                    base_color,
                    saturation=background_saturation,
                    lightness=background_lightness,
                )
            else:
                final_color = base_color
            alpha = background_alpha if background_alpha is not None else 1.0
            ec = background_edgecolor or edgecolor
            lw = background_linewidth or linewidth
        else:
            final_color = base_color
            alpha = 1.0
            ec = edgecolor
            lw = linewidth

        colors.append(final_color)
        alphas.append(alpha)
        edge_colors.append(ec)
        line_widths.append(lw)

    plot_gdf["_color"] = colors
    plot_gdf["_alpha"] = alphas
    plot_gdf["_edgecolor"] = edge_colors
    plot_gdf["_linewidth"] = line_widths

    # Batch plot: group by uniform styling parameters → one matplotlib call per group
    # instead of one call per geometry.  In practice at most 3 groups exist:
    # highlighted partitions, non-highlighted (background) partitions, complement.
    partition_collections: list[Collection] = []
    complement_collections: list[Collection] = []
    for style_key, group in plot_gdf.groupby(["_alpha", "_edgecolor", "_linewidth", "is_complement"], sort=False):
        alpha, ec, lw, is_comp = style_key
        before = len(ax.collections)
        gpd.GeoDataFrame(group[["geometry"]], crs=plot_gdf.crs).plot(
            ax=ax,
            color=group["_color"].tolist(),
            alpha=alpha,
            edgecolor=ec,
            linewidth=lw,
            **kwargs,
        )
        new_colls = list(ax.collections[before:])
        if is_comp:
            complement_collections.extend(new_colls)
        else:
            partition_collections.extend(new_colls)

    ax.set_aspect("equal")

    # Add legend/colorbar
    legend_art: Legend | None = None
    colorbar_art: Colorbar | None = None
    if legend and constant_color is None:
        if is_categorical:
            # Categorical legend — reuse cat_values and cat_colors_map computed above
            handles = []
            for val in cat_values:
                c = palette[val] if palette and val in palette else cat_colors_map.get(val, "#888888")
                handles.append(plt.Rectangle((0, 0), 1, 1, facecolor=c, edgecolor=edgecolor, label=str(val)))
            if handles:
                ax.legend(handles=handles, loc="best")
                legend_art = ax.get_legend()
        else:
            # Continuous colorbar
            if vmin is not None and vmax is not None:
                guide = dict(legend_kwargs or {})
                label = guide.pop("label", legend_label)
                colorbar_art = st.add_colorbar(
                    ax.figure,
                    ax,
                    cmap,
                    norm_obj if norm_obj is not None else Normalize(vmin=vmin, vmax=vmax),
                    label,
                    **guide,
                )

    # Set title
    if highlight_set is not None:
        highlight_str = ", ".join(sorted(highlight_set))
        ax.set_title(f"Highlighted: {highlight_str}")
    elif color_by == "area":
        ax.set_title("Partitions by Area")
    elif color_by == "category":
        ax.set_title("Partitions by Category")
    elif color_by_columns is not None:
        ax.set_title(f"Partitions by {', '.join(set(color_by_columns))}")

    from .plot_results import PartitionsPlotResult

    return PartitionsPlotResult(
        projection=view,
        ax=ax,
        partition_collections=partition_collections,
        complement_collections=complement_collections,
        colorbar=colorbar_art,
        legend=legend_art,
    )
