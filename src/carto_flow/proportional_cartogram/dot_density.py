"""
Dot density map generation for GeoDataFrames.

Provides functions to generate randomly positioned markers inside geometries
proportional to column values, and to visualize them as dot density maps.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal

import geopandas as gpd
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .._plot_params import deprecated_palette, deprecated_params
from ..geo_utils.local import LocalProjections
from ..geo_utils.projection import resolve_projection
from ..geo_utils.validity import collections_to_polygons, reject_empty, reject_points_with_value
from ..style import resolve_style, styled

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.collections import Collection, PathCollection
    from matplotlib.legend import Legend
    from shapely.geometry.base import BaseGeometry

    from .plot_results import DotDensityPlotResult

__all__ = ["generate_dot_density", "plot_dot_density"]


def _sample_points_in_geometry(
    geom: BaseGeometry,
    n: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Sample n random points uniformly inside a geometry using rejection sampling.

    Parameters
    ----------
    geom : BaseGeometry
        Shapely geometry to sample from.
    n : int
        Number of points to generate.
    rng : np.random.Generator
        NumPy random generator for reproducibility.

    Returns
    -------
    np.ndarray
        Array of shape (n, 2) with (x, y) coordinates. Returns empty array
        if n == 0 or geometry is empty.
    """
    if n <= 0 or geom is None or geom.is_empty:
        return np.empty((0, 2))

    minx, miny, maxx, maxy = geom.bounds
    w, h = maxx - minx, maxy - miny
    if w == 0 or h == 0:
        return np.empty((0, 2))

    # Use shapely.contains_xy for vectorized point-in-polygon (shapely >= 2.0)
    try:
        from shapely import contains_xy as _contains_xy

        def _inside(xs, ys):
            return _contains_xy(geom, xs, ys)

    except (ImportError, AttributeError):
        from shapely.geometry import Point

        def _inside(xs, ys):
            return np.array([geom.contains(Point(x, y)) for x, y in zip(xs, ys, strict=False)])

    collected: list[np.ndarray] = []
    collected_count = 0
    batch_size = max(n * 4, 100)

    while collected_count < n:
        xs = rng.uniform(minx, maxx, batch_size)
        ys = rng.uniform(miny, maxy, batch_size)
        mask = _inside(xs, ys)
        pts = np.column_stack([xs[mask], ys[mask]])
        if len(pts) > 0:
            collected.append(pts)
            collected_count += len(pts)

    return np.vstack(collected)[:n]


def generate_dot_density(
    gdf: gpd.GeoDataFrame,
    columns: str | Sequence[str],
    n_dots: int = 100,
    normalization: Literal["sum", "maximum", "row", None] = None,
    invert: bool = False,
    seed: int | None = None,
    projection: Any = "auto",
) -> gpd.GeoDataFrame:
    """
    Generate randomly positioned dots inside geometries to represent variable magnitudes.

    For each geometry, dots are sampled once (one rejection-sampling pass) and then
    assigned to categories by shuffling and slicing. This means dots from different
    categories do not overlap and the full sampling cost is paid once per geometry.

    Parameters
    ----------
    gdf : gpd.GeoDataFrame
        Input GeoDataFrame with polygon geometries.
    columns : str or Sequence[str]
        Column name(s) containing values to represent as dots.

        - **Single string**: Single-variable density plot. The geometry with the
          largest value gets ``n_dots`` markers; others are scaled proportionally.
          Use ``normalization='maximum'`` (or leave ``None``, which applies
          ``'maximum'`` automatically for a single column).
        - **List of strings**: Multi-fraction dot density map. Each column
          contributes dots of a distinct category, colored separately.
    n_dots : int, default=100
        Number of dots for a fully-filled geometry (fraction = 1.0). Each
        geometry gets ``round(fraction * n_dots)`` dots per category. For a
        single column with ``normalization='maximum'``, the geometry with the
        maximum value receives ``n_dots`` dots.
    normalization : {'sum', 'maximum', 'row', None}, default=None
        How to convert column values to fractions:

        - **'sum'**: Divide each value by the sum of all values across all columns
          and rows.
        - **'maximum'**: Divide by the maximum row sum; the geometry with the
          largest total gets ``n_dots`` dots in total.
        - **'row'**: Normalize each row to sum to 1.0 (only valid for multiple
          columns). Every geometry gets exactly ``n_dots`` dots in total.
        - **None**: Use values directly as fractions. Must be in [0, 1] and row
          sums must not exceed 1.0.

        For a single column, ``None`` behaves the same as ``'maximum'``.
    invert : bool, default=False
        Whether to invert computed fractions (1 - fraction).
    seed : int, optional
        Random seed for reproducibility.
    projection : "auto", None, "sphere" or CRS, default "auto"
        The coordinates the cartogram is computed in. ``"auto"`` keeps data without a coordinate system or in an
        equal-area one as it is. Other data that fits in a cap of radius 80 degrees is computed in an equal-area
        projection centered on it, and larger data on the sphere: each region in its own equal-area
        projection, so that the areas are those on the earth. Each region must be smaller than a hemisphere. An equal-area CRS computes in that system,
        and None on the coordinates as given. The result is in the coordinate system of the input.

    Returns
    -------
    gpd.GeoDataFrame
        GeoDataFrame of Point geometries with columns:

        - ``geometry`` : Point
        - ``category`` : str — the column name this dot represents
        - ``original_index`` : the index value of the source row in ``gdf``
        - ``value`` : float — the raw value from the source column

    Raises
    ------
    ValueError
        If columns are not found, contain invalid values, or row sums exceed 1.0
        when ``normalization`` is None.
    TypeError
        If ``gdf`` is not a GeoDataFrame.

    Examples
    --------
    Single-variable density:

    >>> import geopandas as gpd
    >>> from shapely.geometry import box
    >>> gdf = gpd.GeoDataFrame(
    ...     {"population": [1, 3], "agriculture": [1, 2], "industry": [2, 1], "services": [1, 1]},
    ...     geometry=[box(0, 0, 1, 1), box(1, 0, 2, 1)],
    ... )
    >>> dots = generate_dot_density(gdf, "population", n_dots=100,
    ...                             normalization="maximum", seed=0)
    >>> _ = dots.plot(markersize=3)

    Multi-fraction dot density:

    >>> dots = generate_dot_density(
    ...     gdf,
    ...     columns=["agriculture", "industry", "services"],
    ...     n_dots=200,
    ...     normalization="row",
    ...     seed=42,
    ... )
    >>> counts = dots.groupby("category").size()
    """
    # --- Input validation ---
    if not isinstance(gdf, gpd.GeoDataFrame):
        raise TypeError(f"gdf must be a GeoDataFrame, got {type(gdf)}")

    column_list = [columns] if isinstance(columns, str) else list(columns)
    if not column_list:
        raise ValueError("columns cannot be empty")

    is_multi_column = len(column_list) > 1

    for col in column_list:
        if col not in gdf.columns:
            raise ValueError(f"Column '{col}' not found in DataFrame columns: {list(gdf.columns)}")
        if not pd.api.types.is_numeric_dtype(gdf[col]):
            raise ValueError(f"Column '{col}' must contain numeric values")
        if (gdf[col] < 0).any():
            raise ValueError(f"Column '{col}' contains negative values. All values must be non-negative.")
    reject_empty(gdf)
    reject_points_with_value(gdf, gdf[column_list].to_numpy(dtype=float))

    valid_normalizations = {"sum", "maximum", "row", None}
    if normalization not in valid_normalizations:
        raise ValueError(f"Invalid normalization '{normalization}'. Must be one of: {valid_normalizations}")

    if normalization == "row" and not is_multi_column:
        raise ValueError(
            "normalization='row' is only valid for multiple columns. "
            "For a single column, use 'sum', 'maximum', or None."
        )

    # --- Compute fractions ---
    values = gdf[column_list].values.astype(float)
    row_sums = values.sum(axis=1)

    if row_sums.sum() == 0:
        raise ValueError("All values are zero. Cannot compute meaningful dot counts.")

    # For a single column with normalization=None, treat as 'maximum'
    effective_normalization = normalization
    if not is_multi_column and normalization is None:
        effective_normalization = "maximum"

    if effective_normalization == "sum":
        total_sum = row_sums.sum()
        fractions = values / total_sum

    elif effective_normalization == "maximum":
        max_row_sum = row_sums.max()
        if max_row_sum == 0:
            raise ValueError("Maximum row sum is zero. Cannot normalize.")
        fractions = values / max_row_sum

    elif effective_normalization == "row":
        fractions = np.zeros_like(values)
        nonzero_mask = row_sums > 0
        fractions[nonzero_mask] = values[nonzero_mask] / row_sums[nonzero_mask, np.newaxis]

    else:  # normalization is None (multi-column: use values directly)
        fractions = values.copy()

    if invert:
        fractions = np.clip(1.0 - fractions, 0.0, 1.0)

    # Validate fractions
    frac_row_sums = fractions.sum(axis=1)
    exceeds_one = frac_row_sums > 1.0 + 1e-9
    if exceeds_one.any():
        bad = np.where(exceeds_one)[0]
        raise ValueError(
            f"Row fractions exceed 1.0 at indices {bad.tolist()}. "
            f"Use normalization='row' to auto-normalize, or ensure values sum to <= 1.0 per row."
        )

    # --- Sample dots ---
    rng = np.random.default_rng(seed)

    gdf = collections_to_polygons(gdf)
    resolution = resolve_projection(gdf, projection)
    local = LocalProjections(gdf) if resolution.sphere else None
    gdf = local.frame if local is not None else resolution.forward(gdf)

    all_records: list[dict] = []
    positions: list[int] = []
    geometries_list = list(gdf.geometry)
    indices = list(gdf.index)

    for i, (geom, orig_idx) in enumerate(zip(geometries_list, indices, strict=False)):
        row_fracs = fractions[i]
        row_vals = values[i]

        # Integer dot counts per category
        counts = np.array([round(float(f) * n_dots) for f in row_fracs])
        total = int(counts.sum())

        if total == 0 or geom is None or geom.is_empty:
            continue

        # Single rejection-sampling pass for all dots in this geometry
        pts = _sample_points_in_geometry(geom, total, rng)
        if len(pts) == 0:
            continue

        # Shuffle and assign to categories by slicing
        idx_perm = rng.permutation(len(pts))
        pts = pts[idx_perm]

        start = 0
        for j, (col_name, count) in enumerate(zip(column_list, counts, strict=False)):
            count = int(count)
            if count == 0:
                start += count
                continue
            end = start + count
            chunk = pts[start:end]
            start = end
            for x, y in chunk:
                from shapely.geometry import Point

                all_records.append({
                    "geometry": Point(x, y),
                    "category": col_name,
                    "original_index": orig_idx,
                    "value": float(row_vals[j]),
                })
                positions.append(i)

    crs = resolution.input_crs if resolution.sphere or resolution.reprojected else gdf.crs
    if not all_records:
        return gpd.GeoDataFrame(
            columns=["geometry", "category", "original_index", "value"],
            crs=crs,
        )

    if local is not None:
        points = local.restore_points([record["geometry"] for record in all_records], np.array(positions))
        for record, point in zip(all_records, points, strict=True):
            record["geometry"] = point

    # dots are returned in the coordinate system of the input
    out = gpd.GeoDataFrame(all_records, crs=local.source.crs if local is not None else gdf.crs)
    if resolution.sphere or resolution.reprojected:
        out = out.set_geometry(resolution.backward(out.geometry))
    out.attrs["projection"] = resolution.used
    return out


@deprecated_palette()
@deprecated_params(
    markersize="size",
    reference_facecolor="base_color",
    reference_edgecolor="base_edgecolor",
    reference_linewidth="base_linewidth",
    reference_alpha="base_alpha",
)
@styled
def plot_dot_density(
    gdf: gpd.GeoDataFrame,
    dots_gdf: gpd.GeoDataFrame | None = None,
    columns: str | Sequence[str] | None = None,
    # Dot generation params (only used when dots_gdf is None)
    n_dots: int = 100,
    normalization: Literal["sum", "maximum", "row", None] = None,
    invert: bool = False,
    seed: int | None = None,
    # Dot styling
    cmap: Any = None,
    markersize: float = 4,
    alpha: float | Sequence[float] = 0.7,
    marker: str | Sequence[str] = "o",
    # Base geometry styling
    reference_facecolor: str | None = None,
    reference_edgecolor: str | None = None,
    reference_linewidth: float | None = None,
    reference_alpha: float | None = None,
    # General
    ax: Axes | None = None,
    legend: bool = True,
    projection: Any = "auto",
    **kwargs: Any,
) -> DotDensityPlotResult:
    """
    Plot a dot density map with base geometries as background.

    Dots are placed randomly inside each geometry, with the count per category
    proportional to the corresponding column value. Each category is rendered
    in a distinct color.

    Parameters
    ----------
    gdf : gpd.GeoDataFrame
        Input GeoDataFrame with polygon geometries. Used for the background
        and, when ``dots_gdf`` is None, for generating dots.
    dots_gdf : gpd.GeoDataFrame, optional
        Pre-generated dots from :func:`generate_dot_density`. If provided,
        ``columns``, ``n_dots``, ``normalization``, ``invert``, and ``seed``
        are ignored.
    columns : str or Sequence[str], optional
        Column name(s) for dot generation. Required when ``dots_gdf`` is None.
    n_dots : int, default=100
        Passed to :func:`generate_dot_density` when ``dots_gdf`` is None.
    normalization : {'sum', 'maximum', 'row', None}, default=None
        Passed to :func:`generate_dot_density` when ``dots_gdf`` is None.
    invert : bool, default=False
        Passed to :func:`generate_dot_density` when ``dots_gdf`` is None.
    seed : int, optional
        Passed to :func:`generate_dot_density` when ``dots_gdf`` is None.
    cmap : str, Colormap or dict[str, str], optional
        Colormap of the categorical colors. Defaults to the categorical colors of the style, else ``'tab10'``. A dict
        maps category names to colors; categories that are not in the dict take the colors of the colormap.
    markersize : float, default=4
        Marker size in points.
    alpha : float or Sequence[float], default=0.7
        Marker transparency. A single float applies to all categories. A
        sequence of floats sets transparency per category, in the order
        categories appear in ``dots_gdf["category"].unique()``. Length must
        match the number of categories.
    marker : str or Sequence[str], default='o'
        Matplotlib marker style. A single string applies to all categories.
        A sequence sets the marker per category (same ordering and length
        rules as ``alpha``). Any marker accepted by ``ax.scatter()`` works,
        e.g. ``'o'``, ``'s'``, ``'^'``, ``'*'``.
    reference_facecolor : str, optional
        Fill color for the background (reference) geometries. Defaults to the reference fill of the style, else
        ``'#e0e0e0'``.
    reference_edgecolor : str, optional
        Edge color for background geometries. Defaults to the reference edge color of the style, else ``'white'``.
    reference_linewidth : float, optional
        Edge line width for background geometries. Defaults to the reference line width of the style, else 0.5.
    reference_alpha : float, optional
        Transparency for background geometries. Defaults to the reference alpha of the style, else 1.0.
    ax : matplotlib.axes.Axes, optional
        Axes to plot on. If None, a new figure is created.
    legend : bool, default=True
        Whether to add a legend for dot categories.
    projection : "auto", None or CRS, optional
        Coordinates of the axes. ``"auto"`` (default) is an equal-area projection: the one the result was computed
        in, or Equal Earth for a result computed on the sphere. None is the coordinate system of the input. Areas
        are proportional on screen only in an equal-area system.
    **kwargs
        Additional keyword arguments passed to ``ax.scatter()``.

    Returns
    -------
    DotDensityPlotResult
        Result with axes, scatter collections, base polygon collection, and legend.

    Examples
    --------
    Quick single-variable density plot:

    >>> import geopandas as gpd
    >>> from shapely.geometry import box
    >>> gdf = gpd.GeoDataFrame(
    ...     {"population": [1, 3], "agriculture": [1, 2], "industry": [2, 1], "services": [1, 1]},
    ...     geometry=[box(0, 0, 1, 1), box(1, 0, 2, 1)],
    ... )
    >>> result = plot_dot_density(gdf, columns="population",
    ...                           n_dots=100, normalization="maximum")

    Multi-fraction with custom colors:

    >>> result = plot_dot_density(
    ...     gdf,
    ...     columns=["agriculture", "industry", "services"],
    ...     normalization="row",
    ...     cmap={"agriculture": "#4daf4a", "industry": "#377eb8", "services": "#e41a1c"},
    ...     n_dots=150,
    ... )

    Reuse pre-generated dots:

    >>> dots = generate_dot_density(gdf, "population", n_dots=100, seed=0)
    >>> result = plot_dot_density(gdf, dots_gdf=dots)
    """
    from carto_flow.geo_utils.view import view_crs, view_frame

    from .plot_results import DotDensityPlotResult

    if ax is None:
        _, ax = plt.subplots(1, 1, figsize=(10, 8))

    st = resolve_style()
    reference_facecolor = reference_facecolor or st.reference_facecolor or "#e0e0e0"
    reference_edgecolor = reference_edgecolor or st.reference_edgecolor or "white"
    if reference_linewidth is None:
        reference_linewidth = st.reference_linewidth if st.reference_linewidth is not None else 0.5
    if reference_alpha is None:
        reference_alpha = st.reference_alpha if st.reference_alpha is not None else 1.0

    palette: dict[str, str] | None = None
    if isinstance(cmap, dict):
        palette, cmap = cmap, None
    cmap_given = cmap is not None

    # Generate dots if not provided
    if dots_gdf is None:
        if columns is None:
            raise ValueError("Either dots_gdf or columns must be provided.")
        dots_gdf = generate_dot_density(
            gdf,
            columns=columns,
            n_dots=n_dots,
            normalization=normalization,
            invert=invert,
            seed=seed,
        )

    view = view_crs(projection, dots_gdf.attrs.get("projection"), gdf.crs)
    gdf, dots_gdf = view_frame(gdf, view), view_frame(dots_gdf, view)

    # Plot base geometries
    base_collection: Collection | None = None
    before = len(ax.collections)
    gdf.plot(
        ax=ax,
        color=reference_facecolor,
        edgecolor=reference_edgecolor,
        linewidth=reference_linewidth,
        alpha=reference_alpha,
    )
    new_colls = list(ax.collections[before:])
    if new_colls:
        base_collection = new_colls[0]

    # Determine categories and colors
    if len(dots_gdf) == 0:
        ax.set_aspect("equal")
        return DotDensityPlotResult(
            projection=view,
            ax=ax,
            dot_collections=[],
            base_collection=base_collection,
            legend=None,
        )

    categories = list(dots_gdf["category"].unique())
    if cmap is None:
        cmap = "tab10"
    colormap = plt.get_cmap(cmap)
    style_colors = st.categorical_colors(categories) if not cmap_given else None
    category_colors: dict[str, str] = {}
    for i, cat in enumerate(categories):
        if palette and cat in palette:
            category_colors[cat] = palette[cat]
        elif style_colors is not None:
            category_colors[cat] = style_colors[i]
        else:
            category_colors[cat] = mcolors.to_hex(
                colormap(i % colormap.N if hasattr(colormap, "N") else i / max(len(categories) - 1, 1))
            )

    # Resolve alpha and marker per category
    if isinstance(alpha, (int, float)):
        alpha_vals = [float(alpha)] * len(categories)
    else:
        alpha_vals = list(alpha)
        if len(alpha_vals) != len(categories):
            raise ValueError(
                f"alpha has {len(alpha_vals)} values but there are {len(categories)} "
                f"categories: {categories}. Provide a single float or one value per category."
            )

    if isinstance(marker, str):
        marker_vals = [marker] * len(categories)
    else:
        marker_vals = list(marker)
        if len(marker_vals) != len(categories):
            raise ValueError(
                f"marker has {len(marker_vals)} values but there are {len(categories)} "
                f"categories: {categories}. Provide a single string or one value per category."
            )

    # Plot dots per category
    dot_collections: list[PathCollection] = []
    for i, cat in enumerate(categories):
        subset = dots_gdf[dots_gdf["category"] == cat]
        xs = subset.geometry.x.values
        ys = subset.geometry.y.values
        sc = ax.scatter(
            xs,
            ys,
            c=category_colors[cat],
            s=markersize,
            alpha=alpha_vals[i],
            marker=marker_vals[i],
            label=cat,
            **kwargs,
        )
        dot_collections.append(sc)

    ax.set_aspect("equal")

    # Legend
    legend_art: Legend | None = None
    if legend and categories:
        legend_art = ax.legend(loc="best", title="Category", markerscale=2)

    return DotDensityPlotResult(
        projection=view,
        ax=ax,
        dot_collections=dot_collections,
        base_collection=base_collection,
        legend=legend_art,
    )
