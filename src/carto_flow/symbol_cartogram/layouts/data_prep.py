"""Data preparation for symbol cartogram layouts.

This module provides utilities to prepare GeoDataFrame data for layout
algorithms, including computing symbol sizes based on data values and
extracting geographic information.
"""

from __future__ import annotations

import numbers
import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from ...geo_utils.plane import RADIUS
from ...geo_utils.prescale import components_from_adjacency
from ..adjacency import adjacency_matrix, compute_adjacency
from ..options import AdjacencyMode
from ._aspect import check_aspect_for_points, region_aspects, split_aspect
from ._shapes import SphereShape, bordering_pairs, lonlat, read_shapes

if TYPE_CHECKING:
    import geopandas as gpd

    from ._points import PointInput


@dataclass
class Sizing:
    """How the symbols of a tile layout were sized: the settings, and the areas the sizes are measured against."""

    size: str | None  # the sizing column
    size_scale: Literal["sqrt", "linear", "log"]
    size_reference: Literal["max", "mean"] | float
    size_clip: bool
    tile_size_expansion: Literal["shared", "copied"]
    per_tile: bool  # one size per tile (``tile_count``), not per region
    unit_radius: float  # radius of the symbol of the reference value
    total_area: float  # what the symbol areas add up to with "mean"
    coverage_radius: float = 0.0  # radius of a symbol that fills its tile; set by the layout, as is spacing
    spacing: float = 0.0


@dataclass
class LayoutData:
    """Preprocessed data for layout algorithms.

    Created by prepare_layout_data(). Advanced users can inspect/modify
    before passing to Layout.compute().

    Attributes
    ----------
    positions : NDArray[np.floating]
        Initial positions (centroids), shape (N, 2).
        When tile_count is set, N = Σcounts (expanded); otherwise N = G.
    sizes : NDArray[np.floating]
        Area-equivalent symbol sizes (circle radii), shape (N,).
        Symbol area = pi x size^2. Use area_factor to convert to native
        half-extent for rendering.
    adjacency : NDArray[np.floating]
        Adjacency matrix, shape (N, N).
    bounds : tuple[float, float, float, float]
        Geographic bounds (xmin, ymin, xmax, ymax).
    mean_area : float
        Mean area of input geometries (unit cell area).
    source_gdf : gpd.GeoDataFrame
        Original input geometries.
    valid_mask : NDArray[np.bool_] | None
        Boolean mask indicating which rows had valid (non-null) values.
        None if all values were valid.
    geometry_positions : NDArray[np.floating]
        Original centroid positions at geometry level, shape (G, 2).
        Always G-level (before tile_count expansion).
        When tile_count is absent, equals positions.
    source_indices : NDArray[np.intp] | None
        Mapping from item k (0..N-1) to geometry row in valid source_gdf.
        None when tile_count is absent (implicit identity mapping).
    group_ids : NDArray[np.intp] | None
        Integer group label per item at N-level, shape (N,).
        None when neither group_by nor tile_count is set.
        Already expanded via source_indices when tile_count is used, where
        each geometry is its own group (group k = geometry k), so this is a
        per-symbol source label rather than a user grouping.
    group_ids_G : NDArray[np.intp] | None
        User grouping at G-level (one entry per geometry), shape (G,).
        Set only when ``group_by`` was used (``tile_count`` and ``group_by``
        cannot be combined). None means each geometry is its own group: with
        ``tile_count``, a geometry and its tiles form one block. Layouts that
        group geometries rather than symbols must use this, not ``group_ids``.
    user_adjacency : bool
        Whether ``adjacency`` was supplied by the user rather than computed
        from the geometries. Set by ``create_layout`` with ``adjacency=``;
        set it as well when assigning your own matrix to ``adjacency``.
    projection : str | None
        ``"sphere"`` for a layout on the sphere (``projection="sphere"`` of ``create_layout``), else None. On the
        sphere ``positions`` and ``geometry_positions`` are unit vectors of shape (N, 3) and (G, 3), ``sizes`` are
        in meters, ``source_gdf`` and ``bounds`` are in longitude and latitude, and ``shapes`` are the regions as shapes
        of the sphere, in the order of ``source_gdf`` (None for point input without polygons).
    aspect : (N,) array | None
        Width divided by height of each symbol (``aspect`` of ``create_layout``, one value per symbol); None if not
        given.

    """

    positions: NDArray[np.floating]
    sizes: NDArray[np.floating]
    adjacency: NDArray[np.floating]
    bounds: tuple[float, float, float, float]
    mean_area: float
    source_gdf: gpd.GeoDataFrame
    valid_mask: NDArray[np.bool_] | None = None
    geometry_positions: NDArray[np.floating] | None = None
    source_indices: NDArray[np.intp] | None = None
    group_ids: NDArray[np.intp] | None = None
    group_ids_G: NDArray[np.intp] | None = None
    counts_G: NDArray[np.int32] | None = None
    sizes_G: NDArray[np.floating] | None = None
    user_adjacency: bool = False
    projection: str | None = None
    aspect: NDArray[np.floating] | None = None
    # The input was points. ``source_gdf`` then holds the polygons of the points (disks or cells) or, when the layout
    # reads none, the points. ``total_area`` is the area of the boundary, which the symbols cover; it is None for
    # polygon input, where the layouts take the area of the geometries.
    point_input: bool = False
    total_area: float | None = None
    shapes: list[SphereShape] | None = None  # the regions on the sphere, in the order of source_gdf
    # Kept for the export of a tile layout: the sizing column, and the group_by value of each group id.
    _size_column: str | None = None
    _group_values: list | None = None
    _sizing: Sizing | None = None


def _check_size_reference(size_reference: object) -> None:
    """Raise ValueError unless *size_reference* is "max", "mean" or a positive finite number."""
    if isinstance(size_reference, str):
        valid = size_reference in ("max", "mean")
    else:
        valid = (
            isinstance(size_reference, numbers.Real)
            and not isinstance(size_reference, bool)
            and 0 < float(size_reference) < np.inf
        )
    if not valid:
        raise ValueError(
            f'Unknown size_reference {size_reference!r}: pass "max" (the largest value fills a cell), "mean" '
            "(the symbol areas add up to the cell areas), a positive number (a symbol of that value fills a cell), "
            "or omit the argument to take the layout's own default."
        )


def _relative_sizes(
    values: ArrayLike,
    scale: Literal["sqrt", "linear", "log"],
    size_reference: Literal["max", "mean"] | float,
    size_clip: bool,
) -> NDArray[np.floating]:
    """Scaled radii relative to that of the reference value if it is a number, else to the largest one.

    With ``_reference_factor`` this is the rule of ``size_reference``. The two are separate because the layouts make
    one symbol per tile in between.
    """

    def scaled(x: ArrayLike) -> NDArray[np.floating]:
        if scale == "sqrt":
            return np.sqrt(x)
        if scale == "linear":
            return np.array(x, dtype=float)
        if scale == "log":
            return np.log1p(x)
        raise ValueError(f"Unknown scale: {scale}")

    radii = scaled(np.abs(np.asarray(values, dtype=float)))
    if not isinstance(size_reference, str):
        relative = radii / scaled(float(size_reference))
        return np.clip(relative, 0, 1) if size_clip else relative
    largest = radii.max()
    return radii / largest if largest > 0 else np.zeros_like(radii)


def _reference_factor(
    relative: NDArray[np.floating],
    size_reference: Literal["max", "mean"] | float,
    unit_size: float,
    total_area: float,
) -> float:
    """Factor from the radii of ``_relative_sizes``, one per symbol, to sizes.

    *unit_size* is the radius of the reference value for "max" and for a number; for "mean" the symbol areas add up
    to *total_area*.
    """
    if not isinstance(size_reference, str):
        return float(unit_size)
    if size_reference == "max":
        largest = float(relative.max())
        return float(unit_size / largest) if largest > 0 else 1.0
    current_total = float(np.pi * np.sum(relative**2))
    return float(np.sqrt(total_area / current_total)) if current_total > 0 else 1.0


def _finite_sizes(values: ArrayLike, size: str) -> NDArray[np.floating]:
    """The values of the sizing column as floats; infinite ones become the largest finite one, with a warning."""
    out = np.asarray(values, dtype=float)
    inf_mask = np.isinf(out)
    if np.any(inf_mask):
        n_inf = int(np.sum(inf_mask))
        finite_vals = out[~inf_mask]
        replacement = float(np.max(finite_vals)) if len(finite_vals) > 0 else 0.0
        warnings.warn(
            f"Found {n_inf} infinite value(s) in '{size}'; replacing with max finite value ({replacement})",
            UserWarning,
            stacklevel=3,
        )
        out = out.copy()
        out[inf_mask] = replacement
    return out


def _region_sizes(
    values: ArrayLike | None,
    n_regions: int,
    scale: Literal["sqrt", "linear", "log"],
    size_reference: Literal["max", "mean"] | float,
    size_clip: bool,
) -> tuple[NDArray[np.floating], Literal["max", "mean"] | float]:
    """Relative size of every region, and the reference that applies to them.

    Without *values* all are one. A number names a value of the sizing column, so it then has no effect.
    """
    if values is None:
        return np.ones(n_regions), size_reference if isinstance(size_reference, str) else "mean"
    return _relative_sizes(values, scale, size_reference, size_clip), size_reference


def _per_tile_sizes(
    relative: NDArray[np.floating], source_indices: NDArray[np.intp], counts: NDArray, expansion: str
) -> NDArray[np.floating]:
    """The relative sizes of the regions for their tiles; see ``tile_size_expansion``."""
    if expansion == "shared":
        # Area-preserving: radius_copy = r_i / sqrt(K_i)
        return relative[source_indices] / np.sqrt(counts[source_indices].astype(float))
    return relative[source_indices]  # "copied"


def compute_symbol_sizes(
    values: ArrayLike,
    *,
    scale: Literal["sqrt", "linear", "log"] = "sqrt",
    size_reference: Literal["max", "mean"] | float = "max",
    unit_size: float = 1.0,
    size_clip: bool = True,
) -> NDArray[np.floating]:
    """Compute symbol sizes from data values.

    Uses abs(values) for size computation. Sign can be used for styling.

    The returned sizes are **area-equivalent radii**, meaning the symbol
    area equals pi x size^2. This ensures symbols of different shapes with
    the same size have the same visual area.

    Parameters
    ----------
    values : array-like
        Data values to scale.
    scale : str
        "sqrt": Area ∝ value (perceptually accurate, default)
        "linear": Size ∝ value
        "log": Logarithmic scaling via log(1 + x)
    size_reference : {"max", "mean"} or float
        The value whose symbol has the radius *unit_size*.

        - ``"max"`` *(default)*: the largest value.
        - ``"mean"``: the mean symbol area is that of a circle of radius
          *unit_size*; with the ``"sqrt"`` scale this is the symbol of the
          mean value.
        - a positive number: that value, whatever the data. Values of the same
          number then share one size scale.
    unit_size : float
        Radius of the symbol of the reference. Default 1.
    size_clip : bool
        With a number as *size_reference*, whether values above it get
        *unit_size* (default) or a larger size.

    Returns
    -------
    np.ndarray
        Symbol sizes (area-equivalent radii), always non-negative.

    Examples
    --------
    >>> compute_symbol_sizes([1, 4, 9]).round(2).tolist()
    [0.33, 0.67, 1.0]
    >>> compute_symbol_sizes([1, 4, 9], size_reference=36, unit_size=6).tolist()
    [1.0, 2.0, 3.0]
    >>> sizes = compute_symbol_sizes([1, 4, 9], size_reference="mean")
    >>> round(float((sizes**2).mean()), 6)
    1.0

    """
    _check_size_reference(size_reference)
    relative = _relative_sizes(values, scale, size_reference, size_clip)
    total_area = float(np.pi * unit_size**2 * relative.size)
    return relative * _reference_factor(relative, size_reference, unit_size, total_area)


def _collapse(positions: NDArray, group_ids: NDArray, weights: NDArray, fraction: float) -> NDArray:
    """*positions* moved by *fraction* toward the weighted centroid of their group."""
    out = positions.copy()  # don't mutate the geometry_positions reference
    for g in np.unique(group_ids):
        mask = group_ids == g
        w = weights[mask]
        w_sum = float(w.sum())
        center = (positions[mask] * w[:, None]).sum(axis=0) / w_sum if w_sum > 0 else positions[mask].mean(axis=0)
        out[mask] = positions[mask] + fraction * (center - positions[mask])
    return out


def prepare_layout_data(
    gdf: gpd.GeoDataFrame,
    size: str | None = None,
    *,
    tile_count: str | None = None,
    group_by: str | None = None,
    size_scale: Literal["sqrt", "linear", "log"] = "sqrt",
    size_reference: Literal["max", "mean"] | float = "mean",
    size_clip: bool = True,
    adjacency_mode: AdjacencyMode | Literal["binary", "weighted", "area_weighted"] = "binary",
    distance_tolerance: float | None = None,
    tile_size_expansion: Literal["shared", "copied"] = "copied",
    collapse_group: float = 0.0,
    pre_scale: bool = False,
    points: PointInput | None = None,
    aspect: float | str | ArrayLike | None = None,
    _keep: NDArray[np.bool_] | None = None,
    _shapes: list[SphereShape] | None = None,
) -> LayoutData:
    """Prepare data for layout algorithms.

    This function:

    1. Computes unit cell area as mean geometry area
    2. Extracts centroids as initial positions
    3. Computes symbol sizes (proportional or uniform)
    4. Computes adjacency matrix
    5. Optionally expands rows for tile_count (N = Σcounts)
    6. Optionally encodes group_by as integer labels

    The unit cell is a circle with area equal to the mean geometry area.
    Symbol sizes are area-equivalent radii relative to this unit cell.

    Parameters
    ----------
    gdf : gpd.GeoDataFrame
        Input GeoDataFrame with polygon geometries, or with points and *points*.
    size : str, optional
        Column for proportional sizing. If None, uses uniform sizing
        (all symbols same size as unit cell).
    tile_count : str, optional
        Column with integer tile counts per geometry (N = Σcounts).
        Cannot be combined with group_by.
    group_by : str, optional
        Column whose values define connectivity groups.
        Cannot be combined with tile_count.
    size_scale : str
        Scaling method: "sqrt" (area ∝ value, default), "linear", or "log".
    size_reference : {"max", "mean"} or float
        The value whose symbol fills a cell. A cell has the mean geometry area
        (with ``tile_count``, the total geometry area divided by the number of
        tiles; for points, the area of the boundary divided by the number of
        points). Applied after tile expansion.

        - ``"mean"`` *(default)*: the symbol areas add up to the cell areas,
          so with the ``"sqrt"`` scale a symbol of the mean value fills a
          cell. With ``"copied"`` expansion this accounts for tile counts.
        - ``"max"``: the largest symbol fills a cell. With the ``"sqrt"``
          scale the symbols then cover a fraction ``mean(value) / max(value)``
          of the geometry area.
        - a number: a symbol of that value fills a cell. The sizes then do not
          depend on the column, so cartograms of the same geometries share one
          size scale. The mean geometry area includes rows without a value;
          the area per tile of ``tile_count`` does not. Without *size* a number
          has no effect.
    size_clip : bool
        With a number as *size_reference*, whether values above it get the
        symbol of that number (default) or a larger one.
    adjacency_mode : str
        "binary" (neighbor or not), "weighted" (shared border fraction),
        or "area_weighted" (neighbor area fraction). Neighbors are regions
        whose boundaries run alongside each other for more than 5 % of the
        mean region diameter.
    distance_tolerance : float, optional
        Width of the buffer around each boundary for neighbor detection, in
        coordinate units. Default: 1 % of the mean region diameter.
    tile_size_expansion : str
        How to expand symbol sizes when ``tile_count`` is set:

        - ``"copied"`` *(default)*: each tile has the same area as the
          original geometry symbol (radius ``r_g``).  Combined with
          ``size_reference="mean"``, tiles are all equal when
          ``size=None``.
        - ``"shared"``: each tile's area is scaled by ``1/K_g`` (its radius by
          ``1/√K_g``) so that the K_g tiles of geometry g together cover the
          same area as one un-expanded symbol.
    collapse_group : float
        Pre-collapse starting positions toward each group's area-weighted
        centroid (0-1). At 1.0 all items in a group start coincident at the
        group centroid, matching ``tile_count`` behavior. Area-weighting
        avoids bias toward regions with many small polygons (e.g. NY
        congressional districts clustered around NYC — a simple mean would
        place the NY centroid too far south). At 0.0 (default) geographic
        centroids are used unchanged. ``geometry_positions`` is always left
        unchanged so that ``origin_weight`` in force-based layouts can attract
        symbols back toward geography. Only has effect when ``group_by`` or
        ``tile_count`` is set. Default: 0.0.
    pre_scale : bool
        Uniformly scale each geographically connected component so its area
        matches its share of the data (``tile_count`` if given, else ``size``)
        before any layout step. No effect for single-component inputs.
        This rescales geometry positions and areas, which affects layouts
        that read component geometry. Symbol sizing under
        ``size_reference="max"`` and the ``mean_area``
        reported on the returned ``LayoutData`` are recomputed from the
        rescaled geometries, but are unaffected in practice: each
        component's rescaled area matches its share of the data by
        construction, so the total area — and therefore the mean — is
        unchanged. A component whose data values are all zero is collapsed
        to a zero-area geometry (returned as a ``Polygon`` with
        ``is_valid == False``) rather than left at its original size.
        Values are taken by absolute value, so a component's negative and
        positive values do not cancel out to zero. Default: False.
    points : PointInput, optional
        The prepared point input of *gdf*, which has one row per point (see ``create_layout``). The positions are the
        points, the neighbors are those of ``points.adjacency`` and the area to cover, for ``size_reference`` and
        the unit cell, is ``points.total_area``; no polygon area enters. ``points.shapes`` names the polygons that go
        into ``LayoutData.source_gdf``: for ``"disk"`` a disk around each point that has the area of its symbols, for
        ``"cell"`` the Voronoi cell in the boundary, for None the points. With ``collapse_group`` the position
        of a group is weighted by the symbol areas. Not combined with ``pre_scale``; every row needs a size value.
    aspect : float, str or array-like, optional
        Width divided by height of the symbols: a number, the name of a column, an array with one ratio per row of
        *gdf*, or ``"geometry"``, ``"bbox"`` or ``"moments"`` (ratios derived from the polygon of each region, not
        for *points*). Rows left out (null value, outside the boundary) leave out their ratio. The result is
        ``LayoutData.aspect``.

    Returns
    -------
    LayoutData
        Preprocessed data ready for Layout.compute().

    Examples
    --------
    >>> # Prepare data for layout
    >>> data = prepare_layout_data(gdf, "population")
    >>> # Inspect or modify data
    >>> data.sizes *= 0.9  # Scale down all sizes
    >>> # Pass to layout
    >>> result = layout.compute(data)

    """
    if tile_count is not None and group_by is not None:
        raise ValueError("Cannot set both tile_count and group_by.")

    if not 0 <= collapse_group <= 1:
        raise ValueError("collapse_group must be between 0 and 1")

    _check_size_reference(size_reference)

    if len(gdf) == 0:
        raise ValueError("GeoDataFrame is empty")

    if size is not None and size not in gdf.columns:
        raise ValueError(f"Column '{size}' not found in GeoDataFrame")

    if tile_count is not None and tile_count not in gdf.columns:
        raise ValueError(f"Column '{tile_count}' not found in GeoDataFrame")

    if group_by is not None and group_by not in gdf.columns:
        raise ValueError(f"Column '{group_by}' not found in GeoDataFrame")

    aspect_name, aspect_rows = split_aspect(aspect, gdf)
    check_aspect_for_points(aspect_name, points is not None)

    # Rows that the caller leaves out (points outside the boundary) are dropped like rows with a null value
    kept = np.ones(len(gdf), dtype=bool) if _keep is None else np.asarray(_keep, dtype=bool)
    if not kept.all():
        gdf = gdf[kept]
        if aspect_rows is not None:
            aspect_rows = aspect_rows[kept]

    shapes = None if _shapes is None else [s for s, k in zip(_shapes, kept, strict=True) if k]
    n = len(gdf)

    if points is not None:
        if pre_scale:
            raise ValueError("pre_scale scales the input polygons and is not supported for point input")
        if len(points.positions) != n:
            raise ValueError(f"points has {len(points.positions)} positions for {n} rows")
        if size is not None and size in gdf.columns and pd.isnull(gdf[size].values).any():
            raise ValueError(f"Point input needs a value of '{size}' in every row")

    # 1. Compute unit cell area from mean geometry area; for points, from the area to cover
    if points is not None:
        geometry_areas: NDArray[np.floating] = np.full(n, points.total_area / n)
    else:
        geometry_areas = np.array([g.area for g in (gdf.geometry if shapes is None else shapes)])
    mean_area = float(np.mean(geometry_areas))
    unit_cell_radius = np.sqrt(mean_area / np.pi)

    # 2. Extract centroids (G-level); for point input the points are the positions
    if points is not None:
        geometry_positions = np.array(points.positions, dtype=float)
    elif shapes is not None:
        geometry_positions = lonlat(np.array([s.center for s in shapes]))
    else:
        geometry_positions = np.array([[g.centroid.x, g.centroid.y] for g in gdf.geometry])

    # 3. Compute symbol sizes (G-level)
    valid_mask = kept.copy()
    if size is not None:
        # Proportional sizing
        values = gdf[size].values

        # Handle null values
        null_mask = pd.isnull(values)
        if np.any(null_mask):
            n_null = np.sum(null_mask)
            warnings.warn(f"Skipping {n_null} rows with null values", UserWarning, stacklevel=2)
            valid_mask[kept] = ~null_mask
            # Keep only non-null values
            values = values[~null_mask]
            geometry_positions = geometry_positions[~null_mask]
            geometry_areas = geometry_areas[~null_mask]
            gdf = gdf[~null_mask]
            if shapes is not None:
                shapes = [s for s, null in zip(shapes, null_mask, strict=True) if not null]
            if aspect_rows is not None:
                aspect_rows = aspect_rows[~null_mask]

        # Handle infinite values: replace with max finite value (or 0 if all infinite)
        values = _finite_sizes(values, size)

    sizes_G, reference = _region_sizes(None if size is None else values, n, size_scale, size_reference, size_clip)

    # 4. Compute adjacency (G-level)
    if points is not None:
        if AdjacencyMode(adjacency_mode) != AdjacencyMode.BINARY:
            raise ValueError("Point input has binary neighbors only: use adjacency_mode='binary'")
        adjacency_G = np.array(points.adjacency, dtype=float)
    elif shapes is not None:
        perimeters = np.array([s.length * RADIUS for s in shapes])
        adjacency_G = adjacency_matrix(
            bordering_pairs(shapes, distance_tolerance), perimeters, geometry_areas, AdjacencyMode(adjacency_mode)
        )
    else:
        adjacency_G = compute_adjacency(
            gdf,
            mode=AdjacencyMode(adjacency_mode),
            distance_tolerance=distance_tolerance,
        )

    G = len(gdf)
    aspect_G = region_aspects(aspect_name, aspect_rows, gdf.geometry)

    # 4b. Optional prescaling of connected components
    if pre_scale:
        import shapely

        from ...geo_utils.prescale import prescale_connected_components

        _, components = components_from_adjacency(adjacency_G)
        if len(components) > 1:
            if tile_count is not None:
                ps_values = np.abs(np.asarray(gdf[tile_count].to_numpy(), dtype=float))
            elif size is not None:
                ps_values = np.abs(np.asarray(gdf[size].to_numpy(), dtype=float))
            else:
                ps_values = np.ones(G, dtype=float)
            total_area = float(geometry_areas.sum())
            target_density = float(ps_values.sum()) / total_area if total_area > 0 else 1.0
            prescaled = prescale_connected_components(
                list(gdf.geometry),
                ps_values,
                target_density,
                components=components,
            )
            gdf = gdf.copy()
            gdf.geometry = [shapely.make_valid(g) if g.area > 0 else g for g in prescaled]
            geometry_areas = np.array([g.area for g in gdf.geometry])
            geometry_positions = np.array([[g.centroid.x, g.centroid.y] for g in gdf.geometry])
            mean_area = float(np.mean(geometry_areas))
            unit_cell_radius = np.sqrt(mean_area / np.pi)

    # 5. tile_count expansion
    source_indices = None
    if tile_count is not None:
        counts_raw = np.asarray(gdf[tile_count].values, dtype=float)
        nan_mask = np.isnan(counts_raw)
        if nan_mask.any():
            raise ValueError(
                f"Column '{tile_count}' contains {int(nan_mask.sum())} NaN value(s); "
                "tile counts must be finite integers."
            )
        inf_mask = np.isinf(counts_raw)
        if inf_mask.any():
            raise ValueError(
                f"Column '{tile_count}' contains {int(inf_mask.sum())} infinite value(s); "
                "tile counts must be finite integers."
            )
        counts = counts_raw.astype(np.int32)
        if (counts < 0).any():
            raise ValueError(f"Column '{tile_count}' contains negative values.")
        if not counts.any():
            raise ValueError(f"Column '{tile_count}' is zero in every row; at least one tile is needed.")
        source_indices = np.repeat(np.arange(G, dtype=np.intp), counts)  # (N,)

        positions = geometry_positions[source_indices]  # (N, 2)

        sizes = _per_tile_sizes(sizes_G, source_indices, counts, tile_size_expansion)

        # Block-expand adjacency
        expanded = adjacency_G[np.ix_(source_indices, source_indices)].copy()
        same = source_indices[:, None] == source_indices[None, :]
        np.fill_diagonal(same, False)
        expanded[same] = 1.0  # within-block: copies of same geometry are adjacent
        np.fill_diagonal(expanded, 0)
        adjacency = expanded
    else:
        positions = geometry_positions
        sizes = sizes_G
        adjacency = adjacency_G

    aspect_N = aspect_G if aspect_G is None or source_indices is None else aspect_G[source_indices]

    # 5b. Apply the size reference to N-level sizes
    # When tile_count is set, anchor to tile-level area rather than G-level mean geometry area,
    # so state-level+tile_count and district-level (no tile_count) give comparable symbol sizes.
    if tile_count is not None:
        N_total = int(counts.sum())
        effective_ucr = np.sqrt(float(np.sum(geometry_areas)) / (N_total * np.pi))
    else:
        effective_ucr = unit_cell_radius

    norm_factor = _reference_factor(sizes, reference, float(effective_ucr), float(np.sum(geometry_areas)))
    sizes = sizes * norm_factor

    # 5c. G-level counts/sizes, for layouts that operate on geometries rather than expanded tiles.
    counts_G_out = None
    sizes_G_out = None
    if tile_count is not None:
        counts_G_out = counts
        sizes_G_out = sizes_G * norm_factor

    # 5d. Polygons of the points: a disk or a cell for each; the region of a point holds the symbols of its tiles
    if points is not None:
        import geopandas as gpd

        tile_area = (
            np.bincount(source_indices, weights=sizes**2, minlength=G) if source_indices is not None else sizes**2
        )
        made = points.make_shapes(np.sqrt(tile_area))
        if made is not None:
            gdf = gdf.set_geometry(gpd.GeoSeries(made, index=gdf.index, crs=gdf.crs))
            if points.sphere:
                shapes = read_shapes(gdf)[0]

    # 6. group_by / tile_count group encoding — always expanded to N-level
    # When tile_count is set, each geometry is its own group: group k = geometry k.
    # When group_by is set, encode the column as zero-based integers.
    # `group_ids` is always N-level (one entry per symbol); `group_ids_G` is
    # G-level (one entry per geometry) and is only set when the user asked for
    # a grouping via group_by. With tile_count alone it stays None, which means
    # each geometry is its own group (its tiles must stay together), not that
    # grouping is switched off. See the LayoutData docstring.
    group_ids = None
    group_ids_G = None
    group_values = None
    if tile_count is not None:
        geometry_group_ids = np.arange(G, dtype=np.intp)  # geometry k is group k
        group_ids = geometry_group_ids[source_indices]  # expand to N-level
    elif group_by is not None:
        labels = gdf[group_by].to_numpy()
        values, group_ids_arr = np.unique(labels, return_inverse=True)
        group_values = list(values)
        group_ids = group_ids_arr.astype(np.intp)  # already G-level = N-level (no tile_count)
        group_ids_G = group_ids

    # 7. Collapse positions toward group centroid when requested.
    # For group_by (no tile expansion), use area-weighted centroid so that
    # groups with many small polygons in one corner (e.g. NY congressional
    # districts clustered in NYC) collapse toward the geographic center of
    # the group's territory, matching the state polygon centroid that
    # tile_count would use. For tile_count, all tiles share the same (state)
    # area, so area-weighting reduces to the simple mean.
    if collapse_group > 0 and group_ids is not None:
        # N-level weights: for tile_count use per-tile state area; for group_by use district area.
        if points is not None:
            weights = sizes**2  # the areas of the symbols: point input has no region areas
        else:
            weights = geometry_areas[source_indices] if source_indices is not None else geometry_areas
        positions = _collapse(positions, group_ids, weights, collapse_group)

    return LayoutData(
        positions=positions,
        sizes=sizes,
        adjacency=adjacency,
        bounds=points.bounds if points is not None else tuple(gdf.total_bounds),
        mean_area=mean_area,
        source_gdf=gdf,
        valid_mask=valid_mask if np.any(~valid_mask) else None,
        geometry_positions=geometry_positions,
        source_indices=source_indices,
        group_ids=group_ids,
        group_ids_G=group_ids_G,
        _size_column=size if size is not None else tile_count,
        _group_values=group_values,
        _sizing=Sizing(
            size=size,
            size_scale=size_scale,
            size_reference=size_reference if isinstance(size_reference, str) else float(size_reference),
            size_clip=bool(size_clip),
            tile_size_expansion=tile_size_expansion,
            per_tile=source_indices is not None,
            unit_radius=float(effective_ucr),
            total_area=float(np.sum(geometry_areas)),
        ),
        counts_G=counts_G_out,
        sizes_G=sizes_G_out,
        point_input=points is not None,
        aspect=aspect_N,
        total_area=None if points is None else points.total_area,
        shapes=shapes,
    )
