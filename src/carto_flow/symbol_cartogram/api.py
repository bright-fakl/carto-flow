"""Symbol cartogram creation function and helpers.

This module contains the ``create_symbol_cartogram`` entry point and its
private helpers. The ``__init__`` module re-exports the public function.
"""

from __future__ import annotations

import dataclasses
import warnings
from typing import TYPE_CHECKING, Any, Literal

import geopandas as gpd
import numpy as np
import shapely

from .._result_input import CartogramInput, read_input
from .options import AdjacencyMode
from .result import SymbolCartogram

if TYPE_CHECKING:
    from numpy.typing import ArrayLike, NDArray

    from .layouts import Layout, LayoutResult
    from .layouts.data_prep import LayoutData
    from .styling import Styling


def create_symbol_cartogram(
    gdf: Any,
    size: str | None = None,
    *,
    tile_count: str | None = None,
    group_by: str | None = None,
    aspect: float | str | ArrayLike | None = None,
    # Layout algorithm
    layout: Layout | str = "packing",
    # Preprocessing options (passed to create_layout)
    size_scale: Literal["sqrt", "linear", "log"] = "sqrt",
    size_reference: Literal["max", "mean"] | float | None = None,
    size_clip: bool = True,
    tile_size_expansion: Literal["shared", "copied"] = "copied",
    collapse_group: float = 0.0,
    adjacency_mode: AdjacencyMode = AdjacencyMode.BINARY,
    adjacency: NDArray | None = None,
    distance_tolerance: float | None = None,
    pre_scale: bool = False,
    projection: Any = "auto",
    boundary: Any = None,
    point_shapes: Literal["cell", "disk"] | None = None,
    landmarks: dict[str, gpd.GeoDataFrame] | None = None,
    # Runtime options (passed to create_layout)
    show_progress: bool = True,
    save_history: bool = False,
    # Styling
    styling: Styling | None = None,
) -> SymbolCartogram:
    """Create a symbol cartogram from a GeoDataFrame or the result of another cartogram.

    Each region is represented by a single symbol (circle, square, or hexagon).
    Symbol size is proportional to a data value when ``size`` is
    provided, or uniform when it is omitted.

    This is a convenience function that combines layout computation and styling
    in a single call. For more control, use ``create_layout`` and then apply
    styling via ``LayoutResult.style()`` or ``Styling.apply()``.

    Parameters
    ----------
    gdf : gpd.GeoDataFrame or cartogram result
        Input GeoDataFrame with polygon geometries, or with points (see
        ``boundary``).

        A cartogram result (an object with ``to_geodataframe``, such as the result
        of ``create_flow_cartogram`` or ``create_voronoi_cartogram``, or a
        ``CartogramWorkflow``) stands for its ``to_geodataframe()``. With
        ``projection="auto"``, a result that records the coordinates it was
        computed in (``result.projection``) is continued in those coordinates,
        from the computed regions rather than from the converted polygons: on the
        sphere, the edges of a flow cartogram are the shortest paths between its
        points. ``projection="sphere"`` continues a result computed on the sphere in
        the same way. A result computed on the sphere is not continued there with a
        layout or arguments that the sphere does not support; ``"auto"`` then
        chooses from its polygons. The landmarks of a result are used unless
        ``landmarks`` is given.
    size : str, optional
        Column for proportional sizing. When provided, symbols are sized
        proportionally to values. When absent, all symbols have uniform size.
    tile_count : str, optional
        Column with integer tile counts. When provided, each region is
        represented by that many symbols. Cannot be combined with group_by.
    group_by : str, optional
        Column for grouping symbols. When provided, group_index is stored
        on the result for group-level styling and export. Cannot be combined
        with tile_count. Raises ValueError for layouts whose placement
        ignores the grouping (see ``Layout.supports_group_by``).
    aspect : float, str or array-like, optional
        Width divided by height of the symbols, for layouts with ``shape="rectangle"``
        (``Layout.supports_aspect``): a symbol of area A has the width ``sqrt(A * aspect)`` and the height
        ``sqrt(A / aspect)``. One of:

        - a number: the same ratio for all symbols;
        - the name of a column of ``gdf``, or an array with one ratio per row of ``gdf``: a ratio for each region
          (the tiles of a ``tile_count`` region share it; rows left out leave out their ratio);
        - ``"geometry"``: the ratio of the bounding box of the largest polygon of each region, not clipped;
        - ``"bbox"``: the ratio of the bounding box of the whole region, clipped to 1/3 to 3;
        - ``"moments"``: the ratio of the spread of the area of the region along x and y (the standard deviations
          of the coordinates over the area), clipped to 1/3 to 3.

        The ratios are finite and positive; the default for rectangles is 1. The geometry-derived names read the
        polygons in the coordinates the layout is computed in (see ``projection``) and raise for point input. On the
        sphere each region is read in the equal-area projection centered on it (``"geometry"``: centered on its
        largest polygon).
        Ratios of 1 are accepted for every layout and shape (``shape="square"`` is the rectangle with the aspect 1);
        any other ratio raises ``ValueError`` for layouts without ``supports_aspect`` and for the shapes
        ``"square"`` and ``"circle"``. The ratios of the symbols are ``LayoutResult.aspects``.
    layout : Layout or str
        Layout instance or string shorthand, e.g. "packing", "tiles",
        or "centroid". Defaults to "packing".
        Pass a Layout instance for full control over algorithm options.
    size_scale : str
        Scaling method for proportional sizing: "sqrt", "linear", or "log".
    size_reference : {"max", "mean"} or float, optional
        The value whose symbol fills a cell. A cell has the mean geometry area
        (with ``tile_count``, the total geometry area divided by the number of
        tiles; for points, the area of the boundary divided by the number of
        points); in the tiles layout it is a tile.

        - ``"mean"``: the symbol areas add up to the cell areas, as usual for
          Dorling cartograms. With the ``"sqrt"`` scale a symbol of the mean
          value fills a cell.
        - ``"max"``: the largest symbol fills a cell. With the ``"sqrt"``
          scale the symbols then cover a fraction ``mean(value) / max(value)``
          of the map.
        - a number: a symbol of that value fills a cell. Cartograms of the same
          geometries then share one size scale, whatever their data. The mean
          geometry area includes rows without a value; the area per tile of
          ``tile_count`` does not. Without *size* a number has no effect.

        When omitted, each layout picks its own default: ``"mean"`` for the
        layouts that place symbols by their radii, ``"max"`` for the tiles
        layout.
    size_clip : bool
        With a number as ``size_reference``, whether values above it get the
        symbol of that number (default) or a larger one.
    collapse_group : float
        Pre-collapse starting positions toward each group's centroid (0-1).
        At 1.0 all items in a group start coincident at the group centroid,
        matching ``tile_count`` behavior. Only has effect when ``group_by``
        or ``tile_count`` is set. Default: 0.0.
    adjacency_mode : AdjacencyMode
        How to weight neighbor pairs: BINARY, WEIGHTED, or AREA_WEIGHTED.
        Two regions are neighbors when their boundaries run alongside each
        other for more than 5 % of the mean region diameter (the tiles layout test); a
        corner touch or a strait does not make regions neighbors.
    adjacency : np.ndarray, optional
        Pre-computed adjacency matrix with one row per region, in row order
        (rows with a null ``size`` value are dropped). With ``tile_count`` it
        may instead have one row per tile. If provided, adjacency_mode is
        ignored. With one tile per region, the tiles layout
        takes its neighbor pairs and their weights from this matrix instead of
        from the geometries (values between 0 and 1, see ``TileLayout``); with
        other tile counts it
        ignores the matrix and warns.
    distance_tolerance : float, optional
        Width of the buffer around each boundary for adjacency detection, in
        coordinate units. Default: 1 % of the mean region diameter, the diameter
        of the circle with the mean region area.
    pre_scale : bool
        Uniformly scale each geographically connected component of the input
        so its area matches its share of the data before layout. Useful for
        multi-component inputs (e.g. mainland plus islands). Default False.
    projection : "auto", None, "sphere" or an equal-area CRS, optional
        Where the symbols are placed. ``"auto"`` (default) computes data without a coordinate system or in a
        projection that is equal-area over it as given; projects other data that fits in a circle of radius 80
        degrees to an equal-area projection centered on it; and uses the sphere for larger data. None computes on the
        coordinates as given. ``"sphere"`` places the symbols on the whole earth, for the packing, the centroid and the
        tiles layout: overlaps are removed with great-circle distances and each symbol is drawn in the equal-area
        projection centered on it. The tiles layout gives every region tiles of a hexagon or square grid of the earth; with
        ``"auto"``, data that would need more than the 6,000 tiles of the largest grid is computed in the Equal Earth
        projection, with a warning. ``compactness`` and ``expansion`` of ``PackingLayout`` act along great circles from
        the weighted mean direction of the symbols. If the symbols have no such direction, ``compactness`` has no effect,
        with a warning. If they do not lie within a hemisphere around it, ``expansion`` has no effect, with a warning
        only for a number above 0. ``shape="square"`` and ``"rectangle"`` symbols are north-up in the
        projection centered on each of them; their overlaps are found in a flat approximation per pair, so that very
        large symbols can overlap slightly. ``save_history`` with the centroid layout and ``pre_scale``
        and ``offset`` and tilings other than the hexagon and square of the tiles layout raise with ``"sphere"``, and with
        ``"auto"`` for data computed on the sphere. The other layouts raise with
        ``"sphere"``; with ``"auto"`` they use the Equal Earth projection, with a warning. ``to_geodataframe`` returns
        the coordinate system of the input;
        ``distance_tolerance`` is in meters when the data was projected or is on the sphere.
    boundary : Polygon, MultiPolygon, GeoSeries or GeoDataFrame, optional
        The area to work in for point input, not used with polygons. Required
        with points, except on the sphere, where the default is the whole
        earth. A shapely geometry is in the coordinate system of
        ``gdf``. The positions are the points. Neighbors are the pairs of points
        that are joined by an edge of the Gabriel graph (two points with no
        other point in the disk on the segment between them) that lies in the
        boundary. Symbol sizes are normalized to the area of the boundary and
        the number of points: with ``size_reference="mean"`` the symbols
        together cover the boundary, with ``"max"`` the largest has the area of
        the boundary divided by the number of points. Points outside the
        boundary are ignored, with a warning. Point input has binary neighbors
        (``adjacency_mode="binary"``) and is not supported with ``pre_scale``.
        For sparse points over several landmasses, for example cities of the
        world, pass an outline of the land: without one the neighbor graph holds
        edges across the oceans, and the packing layout contracts the
        continents toward each other.
        On the sphere the Gabriel graph and the cells follow great circles
        (the disk on the segment is a spherical disk), the boundary is read in
        longitude and latitude with edges as for polygon input, and the area of
        the boundary is its area on the earth. ``projection="auto"`` chooses
        from the extent of the boundary, or of the points without one. One point
        with the whole earth raises ``ValueError``. Symbols whose sizes are
        normalized to the whole earth can be impossible to separate, in
        particular when the sizes are similar; a warning then says how many
        pairs overlap. A boundary of a smaller area gives smaller symbols.
    point_shapes : {"cell", "disk"}, optional
        The kind of polygon that a layout reads for point input, for layouts that read polygons (the tiles layout);
        not used with polygons. ``"cell"`` (default): the part of the boundary that is closer to the point than to any
        other point, so that the cells fill the boundary. ``"disk"``: a disk centered on the point, with the area of
        the symbols of that point (a spherical cap on the sphere). The kinds are available on the sphere for layouts
        that read polygons and run on the sphere. A layout that reads no polygons (the centroid, packing and flow-density layouts)
        raises ``ValueError`` when ``point_shapes`` is given.
    landmarks : dict of str to GeoDataFrame, optional
        Named sets of points or polygons to place in the cartogram, for example
        ``{"cities": cities}``, in the coordinate system of ``gdf``;
        ``result.landmarks`` has the same names. A
        landmark of a region ends in the symbol of that region, or in its tiles
        with ``tile_count``, at an approximately similar position; the outline
        of the region is mapped to the outline of its symbol. A landmark outside
        all regions stays where it is. Needs polygon input. On the sphere every
        region and its symbol are mapped in equal-area projections centered on
        them, with directions carried along the great circle between them; the
        landmarks of a region that covers more than half of the earth stay where
        they are, with a warning.
    show_progress : bool
        Display progress feedback during placement.
    save_history : bool
        Record position snapshots per iteration.
    styling : Styling or None
        Styling configuration. If None, uses defaults (circle symbol, scale=1.0).

    Returns
    -------
    SymbolCartogram
        Result object containing symbol geometries and metrics.

    Examples
    --------
    Proportional sizing (Dorling-style):

    >>> result = create_symbol_cartogram(gdf, "population")

    With layout options:

    >>> from carto_flow.symbol_cartogram import PackingLayout, PackingLayoutOptions
    >>> layout = PackingLayout(PackingLayoutOptions(spacing=0.1, max_iterations=1000))
    >>> result = create_symbol_cartogram(gdf, "population", layout=layout)

    With styling:

    >>> from carto_flow.symbol_cartogram import Styling
    >>> styling = Styling(symbol="hexagon", scale=0.9)
    >>> result = create_symbol_cartogram(gdf, "population", styling=styling)

    Tiles layout with preprocessing options:

    >>> result = create_symbol_cartogram(
    ...     gdf, "population",
    ...     layout="tiles",
    ...     size_scale="linear",
    ...     adjacency_mode=AdjacencyMode.WEIGHTED,
    ...     show_progress=False,
    ... )

    """
    from ..geo_utils.landmark_sets import check_sets
    from ..geo_utils.projection import warn_off_the_map
    from ..geo_utils.validity import check_landmarks
    from .styling import Styling as StylingClass

    source = read_input(gdf, projection)
    gdf = source.frame
    if landmarks is None:
        landmarks = source.landmarks
    landmarks = check_sets(landmarks)
    if landmarks is not None:
        for frame in landmarks.values():
            check_landmarks(frame, gdf, polygons=True)
        if (gdf.geom_type == "Point").any():
            raise ValueError("landmarks are mapped from the outlines of the regions and need polygon input")

    # Create layout
    layout_result = create_layout(
        source,
        size,
        tile_count=tile_count,
        group_by=group_by,
        aspect=aspect,
        layout=layout,
        size_scale=size_scale,
        size_reference=size_reference,
        size_clip=size_clip,
        tile_size_expansion=tile_size_expansion,
        collapse_group=collapse_group,
        adjacency_mode=adjacency_mode,
        adjacency=adjacency,
        distance_tolerance=distance_tolerance,
        pre_scale=pre_scale,
        projection=projection,
        boundary=boundary,
        point_shapes=point_shapes,
        show_progress=show_progress,
        save_history=save_history,
    )

    # Apply styling
    if styling is None:
        styling = StylingClass()
    elif isinstance(styling, dict):
        styling = StylingClass(**styling)

    cartogram = styling.apply(layout_result)
    # Store source_gdf reference for attribute merging
    cartogram._source_gdf = gdf
    if landmarks is not None:
        cartogram._source_landmarks = landmarks
        cartogram._place_landmarks()
    warn_off_the_map(cartogram.symbols.geometry, cartogram.symbols.crs)
    return cartogram


# ---------------------------------------------------------------------------
# New Layout-Styling Separation API (Phase 3)
# ---------------------------------------------------------------------------


def _per_tile(matrix: np.ndarray, data: LayoutData) -> np.ndarray:
    """A matrix with one row per region expanded to one per tile of ``tile_count``.

    The tiles of a region are neighbors of each other.
    """
    n = len(data.positions)
    source, regions = data.source_indices, data.geometry_positions
    if source is None or regions is None or matrix.shape != (len(regions), len(regions)):
        other = "" if source is None or regions is None else f" or ({len(regions)}, {len(regions)})"
        raise ValueError(f"adjacency must have shape ({n}, {n}){other}, got {matrix.shape}")
    out = matrix[np.ix_(source, source)]
    out[source[:, None] == source[None, :]] = 1.0
    np.fill_diagonal(out, 0.0)
    return out


def create_layout(
    gdf: Any,
    size: str | None = None,
    *,
    tile_count: str | None = None,
    group_by: str | None = None,
    aspect: float | str | ArrayLike | None = None,
    layout: Layout | str = "packing",
    # Preprocessing options
    size_scale: Literal["sqrt", "linear", "log"] = "sqrt",
    size_reference: Literal["max", "mean"] | float | None = None,
    size_clip: bool = True,
    tile_size_expansion: Literal["shared", "copied"] = "copied",
    collapse_group: float = 0.0,
    adjacency_mode: AdjacencyMode = AdjacencyMode.BINARY,
    adjacency: NDArray | None = None,
    distance_tolerance: float | None = None,
    pre_scale: bool = False,
    projection: Any = "auto",
    boundary: Any = None,
    point_shapes: Literal["cell", "disk"] | None = None,
    # Runtime options
    show_progress: bool = True,
    save_history: bool = False,
) -> LayoutResult:
    """Create a layout with preprocessing and algorithm execution.

    This is the first step in the layout-styling separation pattern.
    The returned LayoutResult can be styled multiple times without
    re-running the expensive layout computation.

    Parameters
    ----------
    gdf : gpd.GeoDataFrame or cartogram result
        Input GeoDataFrame with polygon geometries, or with points (see
        ``boundary``), or a cartogram result (see
        :func:`create_symbol_cartogram`; its landmarks are not used here).
    size : str, optional
        Column for proportional sizing.
    tile_count : str, optional
        Column with integer tile counts. Cannot be combined with group_by.
    group_by : str, optional
        Column for grouping symbols. Cannot be combined with tile_count.
        Raises ValueError for layouts whose placement ignores the grouping
        (see ``Layout.supports_group_by``).
    aspect : float, str or array-like, optional
        Width divided by height of the symbols: a number, a column, an array with one ratio per row, or
        ``"geometry"``, ``"bbox"`` or ``"moments"``. See :func:`create_symbol_cartogram`.
    layout : Layout or str
        Layout instance or string shorthand, e.g. "packing", "tiles",
        or "centroid". Defaults to "packing".
    size_scale : str
        Scaling method for proportional sizing: "sqrt", "linear", or "log".
    size_reference : {"max", "mean"} or float, optional
        The value whose symbol fills a cell. A cell has the mean geometry area
        (with ``tile_count``, the total geometry area divided by the number of
        tiles; for points, the area of the boundary divided by the number of
        points); in the tiles layout it is a tile.

        - ``"mean"``: the symbol areas add up to the cell areas, as usual for
          Dorling cartograms. With the ``"sqrt"`` scale a symbol of the mean
          value fills a cell.
        - ``"max"``: the largest symbol fills a cell. With the ``"sqrt"``
          scale the symbols then cover a fraction ``mean(value) / max(value)``
          of the map.
        - a number: a symbol of that value fills a cell. Cartograms of the same
          geometries then share one size scale, whatever their data. The mean
          geometry area includes rows without a value; the area per tile of
          ``tile_count`` does not. Without *size* a number has no effect.

        When omitted, each layout picks its own default: ``"mean"`` for the
        layouts that place symbols by their radii, ``"max"`` for the tiles
        layout.
    size_clip : bool
        With a number as ``size_reference``, whether values above it get the
        symbol of that number (default) or a larger one.
    collapse_group : float
        Pre-collapse starting positions toward each group's centroid (0-1).
        At 1.0 all items in a group start coincident at the group centroid,
        matching ``tile_count`` behavior. Only has effect when ``group_by``
        or ``tile_count`` is set. Default: 0.0.
    adjacency_mode : AdjacencyMode
        How to weight neighbor pairs: BINARY, WEIGHTED, or AREA_WEIGHTED.
        Two regions are neighbors when their boundaries run alongside each
        other for more than 5 % of the mean region diameter (the tiles layout test); a
        corner touch or a strait does not make regions neighbors.
    adjacency : np.ndarray, optional
        Pre-computed adjacency matrix with one row per region, in row order
        (rows with a null ``size`` value are dropped). With ``tile_count`` it
        may instead have one row per tile. If provided, adjacency_mode is
        ignored. With one tile per region, the tiles layout
        takes its neighbor pairs and their weights from this matrix instead of
        from the geometries (values between 0 and 1, see ``TileLayout``); with
        other tile counts it
        ignores the matrix and warns.
    distance_tolerance : float, optional
        Width of the buffer around each boundary for adjacency detection, in
        coordinate units. Default: 1 % of the mean region diameter, the diameter
        of the circle with the mean region area.
    pre_scale : bool
        Uniformly scale each geographically connected component of the input
        so its area matches its share of the data before layout. Useful for
        multi-component inputs (e.g. mainland plus islands). Default False.
    projection : "auto", None, "sphere" or an equal-area CRS, optional
        Where the symbols are placed. ``"auto"`` (default) computes data without a coordinate system or in a
        projection that is equal-area over it as given; projects other data that fits in a circle of radius 80
        degrees to an equal-area projection centered on it; and uses the sphere for larger data. None computes on the
        coordinates as given. ``"sphere"`` places the symbols on the whole earth, for the packing, the centroid and the
        tiles layout: overlaps are removed with great-circle distances and each symbol is drawn in the equal-area
        projection centered on it. The tiles layout gives every region tiles of a hexagon or square grid of the earth; with
        ``"auto"``, data that would need more than the 6,000 tiles of the largest grid is computed in the Equal Earth
        projection, with a warning. ``compactness`` and ``expansion`` of ``PackingLayout`` act along great circles from
        the weighted mean direction of the symbols. If the symbols have no such direction, ``compactness`` has no effect,
        with a warning. If they do not lie within a hemisphere around it, ``expansion`` has no effect, with a warning
        only for a number above 0. ``shape="square"`` and ``"rectangle"`` symbols are north-up in the
        projection centered on each of them; their overlaps are found in a flat approximation per pair, so that very
        large symbols can overlap slightly. ``save_history`` with the centroid layout and ``pre_scale``
        and ``offset`` and tilings other than the hexagon and square of the tiles layout raise with ``"sphere"``, and with
        ``"auto"`` for data computed on the sphere. The other layouts raise with
        ``"sphere"``; with ``"auto"`` they use the Equal Earth projection, with a warning. ``to_geodataframe`` returns
        the coordinate system of the input;
        ``distance_tolerance`` is in meters when the data was projected or is on the sphere.
    boundary : Polygon, MultiPolygon, GeoSeries or GeoDataFrame, optional
        The area to work in for point input, not used with polygons. Required
        with points, except on the sphere, where the default is the whole earth.
        For sparse points over several landmasses, pass an outline of the land,
        so that no neighbor edge crosses an ocean.
        See :func:`create_symbol_cartogram`.
    point_shapes : {"cell", "disk"}, optional
        The kind of polygon that a layout reads for point input. See :func:`create_symbol_cartogram`.
    show_progress : bool
        Display progress feedback during placement.
    save_history : bool
        Record position snapshots per iteration.

    Returns
    -------
    LayoutResult
        Immutable layout result ready for styling.

    Examples
    --------
    >>> # Simple usage - default circle packing layout
    >>> result = create_layout(gdf, "population")

    >>> # String lookup with preprocessing options
    >>> result = create_layout(gdf, "population", layout="tiles", size_scale="linear", show_progress=False)

    >>> # Explicit Layout instance
    >>> from carto_flow.symbol_cartogram import PackingLayout, PackingLayoutOptions
    >>> layout = PackingLayout(PackingLayoutOptions(spacing=0.1))
    >>> result = create_layout(gdf, "population", layout=layout)

    >>> # Then style the result
    >>> cartogram = result.style(symbol="hexagon", scale=0.9)

    >>> # Points in a boundary; the tiles layout reads disks around the points instead of cells
    >>> import geopandas as gpd
    >>> from shapely.geometry import Point, box
    >>> points = gpd.GeoDataFrame({"n": [1, 2, 3]}, geometry=[Point(2, 2), Point(7, 3), Point(5, 8)])
    >>> result = create_layout(
    ...     points, "n", layout="tiles", boundary=box(0, 0, 10, 10), point_shapes="disk", show_progress=False
    ... )

    """
    from .layouts.tiles._on_sphere import SphereGridTooSmall

    arguments: dict[str, Any] = dict(locals())
    del arguments["SphereGridTooSmall"]
    try:
        return _create_layout(**arguments)
    except SphereGridTooSmall as error:
        if not (isinstance(projection, str) and projection == "auto"):
            raise
        warnings.warn(
            f"projection='auto': computing in the Equal Earth projection (EPSG:8857), not on the sphere: {error.reason}",
            UserWarning,
            stacklevel=2,
        )
        if isinstance(gdf, CartogramInput):  # it carries the coordinates that "auto" gave
            arguments["gdf"] = gdf.frame
        arguments["projection"] = "EPSG:8857"
        return _create_layout(**arguments)


def _create_layout(
    gdf: Any,
    size: str | None = None,
    *,
    tile_count: str | None = None,
    group_by: str | None = None,
    aspect: float | str | ArrayLike | None = None,
    layout: Layout | str = "packing",
    # Preprocessing options
    size_scale: Literal["sqrt", "linear", "log"] = "sqrt",
    size_reference: Literal["max", "mean"] | float | None = None,
    size_clip: bool = True,
    tile_size_expansion: Literal["shared", "copied"] = "copied",
    collapse_group: float = 0.0,
    adjacency_mode: AdjacencyMode = AdjacencyMode.BINARY,
    adjacency: NDArray | None = None,
    distance_tolerance: float | None = None,
    pre_scale: bool = False,
    projection: Any = "auto",
    boundary: Any = None,
    point_shapes: Literal["cell", "disk"] | None = None,
    # Runtime options
    show_progress: bool = True,
    save_history: bool = False,
) -> LayoutResult:
    """:func:`create_layout` in the coordinates that *projection* gives."""
    from ..geo_utils.projection import resolve_projection
    from ..geo_utils.validity import collections_to_polygons, reject_empty
    from .layouts import check_aspect_support, check_group_by_support, get_layout, prepare_layout_data
    from .layouts._aspect import check_aspect_for_points, check_aspect_value, is_geometry_aspect
    from .layouts._points import (
        boundary_frame,
        build_point_input,
        build_sphere_point_input,
        is_point_input,
        lonlat_boundary,
        lonlat_points,
        point_rows,
        resolve_point_shapes,
    )
    from .layouts._shapes import shapes_of
    from .layouts._sphere import local_aspects, sphere_data, to_sphere_input, unsupported_options

    # Resolve layout
    if isinstance(layout, str):
        layout = get_layout(layout)

    # Fail before any preprocessing when the layout would ignore group_by
    check_group_by_support(layout, group_by is not None)
    check_aspect_value(aspect)
    check_aspect_support(layout, aspect)
    source = gdf if isinstance(gdf, CartogramInput) else read_input(gdf, projection)
    gdf, computed, continued = source.frame, source.computed, source.resolution
    if size_reference is None:
        size_reference = layout.default_size_reference

    gdf = collections_to_polygons(gdf)
    if computed is not None:
        computed = collections_to_polygons(computed)
    reject_empty(gdf)
    unsupported = unsupported_options(layout, pre_scale, save_history)
    point_input = is_point_input(gdf)
    check_aspect_for_points(aspect, point_input)
    frame = None
    if point_input:
        if pre_scale:
            raise ValueError("pre_scale scales the input polygons and is not supported for point input")
        frame = None if boundary is None else boundary_frame(boundary, gdf.crs)
    elif boundary is not None:
        raise ValueError("boundary is used with point input; polygon input provides its own outline")
    elif point_shapes is not None:
        raise ValueError("point_shapes is used with point input")

    # For point input the extent of the computation is that of the boundary, or of the points without one
    if continued is not None and not (
        continued.sphere and (not layout.supports_sphere or unsupported or layout.options_unsupported_on_sphere())
    ):
        resolution = continued
    else:
        computed = None
        resolution = resolve_projection(
            gdf if frame is None else frame,
            projection,
            unsupported=[*unsupported, *layout.options_unsupported_on_sphere()],
            method=type(layout).__name__,
            has_sphere=layout.supports_sphere,
            auto_sphere=layout.sphere_on_auto,
            stacklevel=4,  # the caller of create_layout
        )
    if point_input and frame is None and not resolution.sphere:
        raise ValueError(
            "Point input needs a boundary: pass boundary=<polygon of the area to work in>, "
            "for example the outline of the country the points lie in. Only on the sphere "
            "(projection='sphere', or 'auto' for points spread over the earth) is the default the whole earth."
        )

    points = inside = shapes_on_sphere = None
    if not point_input:
        if resolution.sphere and computed is not None and source.state is not None:
            # the map of the result, whose polygons *computed* has
            shapes_on_sphere, gdf = shapes_of(source.state.map(), source.state.ring_areas), computed
        elif resolution.sphere:
            shapes_on_sphere, gdf = to_sphere_input(gdf if computed is None else computed)
        else:
            gdf = resolution.forward(gdf) if computed is None else computed
    else:
        # The extent of the computation, the neighbors and the area to cover come from the points and the boundary
        shapes = resolve_point_shapes(layout, point_shapes)
        if resolution.sphere:
            # Points and boundary are in longitude and latitude
            outline = lonlat_boundary(frame)
            xy, inside = point_rows(gdf, size, outline, xy=lonlat_points(gdf))
            gdf = gdf.set_geometry(gpd.GeoSeries(shapely.points(xy), index=gdf.index, crs="EPSG:4326"))
        else:
            gdf = resolution.forward(gdf)
            outline = resolution.forward(frame).geometry.iloc[0]
            xy, inside = point_rows(gdf, size, outline)
        if not inside.any():
            raise ValueError("No row is left: every point lies outside the boundary or has no value")
        build = build_sphere_point_input if resolution.sphere else build_point_input
        points = build(xy[inside], outline, shapes)

    if resolution.sphere and isinstance(aspect, str) and is_geometry_aspect(aspect):
        aspect = local_aspects(shapes_on_sphere or [], aspect)

    # Preprocess
    data = prepare_layout_data(
        gdf,
        size,
        tile_count=tile_count,
        group_by=group_by,
        size_scale=size_scale,
        size_reference=size_reference,
        size_clip=size_clip,
        tile_size_expansion=tile_size_expansion,
        collapse_group=collapse_group,
        adjacency_mode=adjacency_mode,
        distance_tolerance=distance_tolerance,
        pre_scale=pre_scale,
        points=points,
        aspect=aspect,
        _keep=inside,
        _shapes=shapes_on_sphere,
    )

    if resolution.sphere:
        data = sphere_data(data, collapse_group)

    # Override adjacency if provided
    if adjacency is not None:
        n = len(data.positions)
        adj_matrix = np.asarray(adjacency, dtype=float)
        if adj_matrix.shape != (n, n):
            adj_matrix = _per_tile(adj_matrix, data)
        data = dataclasses.replace(data, adjacency=adj_matrix, user_adjacency=True)

    # Compute
    result = layout.compute(data, show_progress=show_progress, save_history=save_history)
    if resolution.input_crs is not None and (resolution.sphere or resolution.reprojected):
        result.input_crs = resolution.input_crs.to_wkt()
    return result
