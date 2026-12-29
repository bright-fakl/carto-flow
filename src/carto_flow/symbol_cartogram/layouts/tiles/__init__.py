"""Tile layout: TileLayout and TileLayoutOptions.

A tile layout replaces each region of a map by one or more tiles of a regular
lattice (hexagons, squares, ...), so that every region has the same visual
weight, or a weight in proportion to its tile count. This module holds the
user-facing classes and the function :meth:`TileLayout._compute` that runs the
whole procedure. The algorithms live in the other modules of this package:

``_single.py`` and ``_anneal.py``
    One tile per region: a linear assignment followed by simulated annealing.
``_allocation.py``
    With ``tile_count`` or ``group_by``: which lattice tiles may be used.
``_assignment.py``
    With ``tile_count`` or ``group_by``: which group gets which tiles, and the
    repair that keeps each group in one piece.
``_links.py``
    A neighbor matrix supplied by the user, and its use inside groups.

Vocabulary used in the code:

*unit*
    What receives tiles: a region, or a ``group_by`` group of regions.
*piece*
    A part of a unit that lies far from the rest of it (an overseas territory).
    A far piece gets its own share of the unit's tiles. Most units have one piece.
*land part*
    A connected area of the map, such as a mainland or an island group.
*lattice*, *window*
    All tiles of the chosen tiling inside a rectangle around the map.
"""

from __future__ import annotations

import dataclasses
import math
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Literal

import numpy as np
import shapely
from numpy.typing import NDArray

from carto_flow.geo_utils.contiguity import match_members

from ....geo_utils.sphere import _Inverse
from ..base import Layout, _apply_kwargs_to_options, _orient_tiling, _validate_lattice_options
from ..data_prep import LayoutData
from ..layout_result import AlgorithmMetrics, LayoutResult, TileLayoutResult
from ._output import _build_geodataframes, _build_transforms, _tile_shares

if TYPE_CHECKING:
    from ...tiling import TilingResult

__all__ = ["TileLayout", "TileLayoutOptions", "TileMetrics"]

_COMPONENTS = ("separate", "connected", "spaced")
_FAR_PART_GAP = 3.0  # gap to the largest part, in tile steps, above which a part counts as far
# The transport step builds dense matrices (one number for every pair of tile and group), whose
# size grows with the square of the number of tiles; above this estimate the user gets a warning.
_MEMORY_WARNING_BYTES = 2.0e9  # estimated size of the dense matrices above which the layout warns
# The tiles of the map window, above which the layout is rejected: about 2.5 GB with few regions.
_MAX_LATTICE = 200_000


@dataclass
class TileMetrics:
    """Algorithm-specific metrics for TileLayout.

    Attributes
    ----------
    tiling : str
        Tiling name.
    tile_size : float
        Size of the lattice tiles: a length, as the tiling reports it and
        :meth:`~carto_flow.symbol_cartogram.Tiling.generate` takes it. The
        option ``tile_scale`` sets the tile area, and this length follows
        from it. On the sphere, the median distance in meters between the
        centers of neighboring tiles.
    n_tiles : int
        Lattice tiles in the window; on the sphere, the tiles of the grid.
    n_allowed : int
        Tiles the assignment could use.
    n_parts : int
        Land parts of the input.
    regions_correct : int
        Geometries with exactly their tile count.
    regions_total : int
        Geometries placed.
    n_split_groups : int
        Groups (the geometries themselves without ``group_by``) whose tiles
        form more than one connected piece.
    n_stray_tiles : int
        Tiles outside the largest piece of their group.
    n_pockets : int
        Unused tiles with more than half of their neighbors used.
    n_holes : int
        Unused tiles that used tiles enclose: no path over unused tiles leads
        from them to the edge of the lattice window.
    n_land_holes : int
        Enclosed unused tiles with more than half of their area over the input
        geometries; None for a cartogram of a tilegram document without input
        geometries.
    pre_morphed : bool
        Whether the assignment used pre-morphed geometries.
    """

    tiling: str = ""
    tile_size: float = 0.0
    n_tiles: int = 0
    n_allowed: int = 0
    n_parts: int = 0
    regions_correct: int = 0
    regions_total: int = 0
    n_split_groups: int = 0
    n_stray_tiles: int = 0
    n_pockets: int = 0
    n_holes: int = 0
    n_land_holes: int | None = 0
    pre_morphed: bool = False


@dataclass
class TileLayoutOptions:
    """Options for the tile layout.

    Parameters
    ----------
    tiling : Tiling or str
        Tile shape: a ``Tiling`` instance or ``"square"``, ``"hexagon"``,
        ``"triangle"``, ``"quadrilateral"``. Default ``"hexagon"``.
    tile_scale : float
        Area of a tile as a multiple of the area that makes the tiles cover
        the input: the area of the geometries divided by the number of tiles.
        At 1 the tiles cover the input; at 1.5 a tile has half as much area
        again, and the layout covers more than the land. At 0.7 a tile has 70
        percent of that area and unused tiles remain under the land. This
        does not depend on ``size_reference``. The symbols change with the
        tiles: a symbol keeps its size relative to its tile, so symbols grow
        and shrink with the tile. A larger ``tile_scale`` gives a rounder, more
        spread-out layout and a different assignment, because distances are
        counted in tile steps and the input positions do not change. A scale
        that gives a lattice of more than 200,000 tiles raises
        ``ValueError``. On the sphere the grid is the one with the fewest tiles
        that has at least one per region and at least as many as the earth
        holds tiles of this area, so the tile count changes in steps and a tile
        can be smaller than this area; more than 6,000 tiles raise
        ``ValueError``. Default 1.0.
    compactness : float or None
        Share of the lattice window that is left unused, on a geometric scale
        in [0, 1]: the layout may use ``round(n * (m / n) ** (1 - compactness))``
        of the ``m`` lattice tiles, where ``n`` tiles are needed. At 1 the
        layout uses exactly ``n`` tiles and follows the outline of the map
        exactly, at the cost of larger displacements; below 1 surplus tiles
        let regions stay near their position. A region uses only tiles of its
        own land mass. Contiguity of groups is repaired for compactness below
        1 and not guaranteed at 1 or close to it; a warning reports groups
        left in more than one piece. None takes the default of the input:
        0.75 with ``tile_count`` or ``group_by``, 0 with one tile per
        region, and 1 for point input, whose boundary is the area to fill. With one tile per region, 0 (with ``components="separate"``)
        leaves every lattice tile usable by every region, with no allocation;
        a larger value, or another ``components``, restricts the
        regions to the allowed tiles of their land mass, which costs some
        neighbor contacts and adds contacts that the input does not have.
        Default None.
    components : {"separate", "connected", "spaced"}
        Where separate land masses (islands, exclaves) are placed: at their
        own position (``"separate"``), against the block of the largest land
        mass on the side of their position (``"connected"``), or with one
        unused tile between them and the block (``"spaced"``). Regions only
        use tiles of their own land mass in all modes. With one tile per
        region the setting takes effect through the allowed tiles: with the
        default compactness of that input (0) and ``"separate"`` nothing is
        restricted, ``"connected"`` and ``"spaced"`` restrict the regions to
        the allowed tiles of their land mass.
    pre_morph : bool
        Morph the geometries into a flow cartogram with equal area per tile
        before the assignment, and assign by the morphed geometries. The land
        masses and the usable tiles still follow the input geometries.
        Recommended when region sizes differ widely. Default False. On the
        sphere the morph is the flow cartogram on the sphere.
    morph_options : MorphOptions or None
        Options for the pre-morph. None gives ``MorphOptions()``.
    spacing : float
        Gap between drawn symbols as a fraction of tile size (0-1). It does
        not change the assignment. Default 0.05.
    rotation : float
        Rotation of the tile lattice in degrees, counter-clockwise, about the
        center of the region that the tiles cover. On the sphere, the rotation
        of the grid about the polar axis, in the direction of increasing
        longitude; the grid repeats every 72 degrees. Default 0.0.
    offset : tuple of float
        Shift of the tile lattice as ``(u, v)`` in multiples of the two
        translation vectors of the lattice (see
        :meth:`~carto_flow.symbol_cartogram.Tiling.with_offset`). Default
        ``(0.0, 0.0)``.
    """

    tiling: object = "hexagon"  # Tiling | str, but avoid circular import
    tile_scale: float = 1.0
    compactness: float | None = None
    components: Literal["separate", "connected", "spaced"] = "separate"
    pre_morph: bool = False
    morph_options: object = None  # MorphOptions | None, imported lazily
    spacing: float = 0.05
    rotation: float = 0.0
    offset: tuple[float, float] = (0.0, 0.0)

    def validate(self) -> None:
        """Validate options."""
        _validate_lattice_options(self.rotation, self.offset)
        if not (math.isfinite(self.tile_scale) and self.tile_scale > 0):
            raise ValueError(f"tile_scale must be a positive number, got {self.tile_scale}")
        if self.compactness is not None and not 0.0 <= self.compactness <= 1.0:
            raise ValueError(f"compactness must be between 0 and 1, got {self.compactness}")
        if self.components not in _COMPONENTS:
            raise ValueError(f"components must be one of {_COMPONENTS}, got {self.components!r}")
        if not 0 <= self.spacing <= 1:
            raise ValueError(f"spacing must be between 0 and 1, got {self.spacing}")


def _beyond_the_map(polygons: list, crs: Any) -> NDArray[np.bool_]:
    """Which of *polygons* reach beyond the area that the projection *crs* covers.

    A map of the whole earth has an outline, and a point beyond it has no longitude and latitude. No polygon does
    without a projected *crs*.
    """
    beyond = np.zeros(len(polygons), dtype=bool)
    if crs is None:
        return beyond
    import pyproj

    crs = pyproj.CRS(crs)
    if crs.is_projected:
        coordinates, polygon = shapely.get_coordinates(np.asarray(polygons, dtype=object), return_index=True)
        beyond[polygon[~_Inverse(crs).covers(coordinates)]] = True
    return beyond


def _on_the_map(tiling: TilingResult, crs: Any) -> TilingResult:
    """The lattice without the tiles that reach beyond the area that the projection *crs* covers.

    A lattice over the bounding box of data on a map of the whole earth reaches beyond the outline of the map. Other
    input is returned unchanged.
    """
    beyond = _beyond_the_map(tiling.polygons, crs)
    return tiling._select(np.flatnonzero(~beyond)) if beyond.any() else tiling


def _check_lattice_size(estimate: float, tile_scale: float) -> None:
    """Reject a map window of more than ``_MAX_LATTICE`` tiles, before any tile is built.

    *estimate* is the area of the window over the area of a tile. It is large for regions that are very small for the
    extent of the map, and for a small *tile_scale*; the number of tiles falls in proportion to a larger *tile_scale*.
    """
    if estimate <= _MAX_LATTICE:
        return
    wanted = tile_scale * estimate / _MAX_LATTICE
    digits = 1 - math.floor(math.log10(wanted))  # two significant digits, rounded up
    wanted = math.ceil(wanted * 10.0**digits) / 10.0**digits
    raise ValueError(
        f"The tile lattice over the map would have about {estimate:.2g} tiles (at most {_MAX_LATTICE} are "
        "supported): the tiles are very small for the extent of the map. "
        f"Use a tile_scale of at least {wanted:g} (an option of TileLayout)."
    )


def _warn_single(n_regions: int, n_lattice: int) -> None:
    """Warn if the matrices of the one-tile-per-region assignment are large: five numbers per region and tile."""
    dense_bytes = 40.0 * n_regions * n_lattice
    if dense_bytes > _MEMORY_WARNING_BYTES:
        warnings.warn(
            f"TileLayout builds dense matrices of about {dense_bytes / 1e9:.1f} GB "
            f"({n_regions} regions, {n_lattice} lattice tiles); use a larger tile_scale or fewer regions to reduce it",
            UserWarning,
            stacklevel=4,
        )


def _warn_dense(n_pieces: int, n_allowed: int, n_lattice: int) -> None:
    """Warn if the dense matrices of the transport are large: *n_allowed* usable tiles of *n_lattice* for *n_pieces*."""
    dense_bytes = 8.0 * (n_pieces * n_lattice + 3.0 * n_allowed**2)
    if dense_bytes > _MEMORY_WARNING_BYTES:
        warnings.warn(
            f"TileLayout builds dense matrices of about {dense_bytes / 1e9:.1f} GB "
            f"({n_pieces} pieces, {n_allowed} usable of {n_lattice} lattice tiles); "
            "lower compactness toward 1 or use fewer regions to reduce it",
            UserWarning,
            stacklevel=4,
        )


def _part_key(part: shapely.Geometry) -> tuple[float, float, float]:
    """Sort key of a part: largest first, ties by position."""
    c = part.centroid
    return (-round(part.area, 6), round(c.x, 6), round(c.y, 6))


def _warn_far_parts(geometries: list, step: float) -> None:
    """Warn about geometries with a distant part that moves their centroid by more than one tile step."""
    rows = []
    for i, g in enumerate(geometries):
        pieces = list(getattr(g, "geoms", [g]))
        if len(pieces) < 2:
            continue
        main = max(pieces, key=lambda p: p.area)
        if g.centroid.distance(main.centroid) > step and max(main.distance(p) for p in pieces) > _FAR_PART_GAP * step:
            rows.append(i)
    if rows:
        listed = ", ".join(map(str, rows[:5])) + (", ..." if len(rows) > 5 else "")
        warnings.warn(
            f"{len(rows)} geometr{'y has' if len(rows) == 1 else 'ies have'} a part far from the largest one "
            f"(row {listed}). It shifts the position of the region and widens the lattice window; "
            "consider removing or separating such parts",
            UserWarning,
            stacklevel=4,
        )


def _canonical_order(geometries: list, bounds: tuple[float, float, float, float]) -> NDArray[np.intp]:
    """Order of geometries by centroid x, then y, then area, independent of their input order.

    Coordinates are rounded relative to the extent of *bounds* so that
    floating-point noise does not change the order; ties keep the input order.

    Processing regions in this fixed order, and not in the order of the input
    rows, is what makes the result identical when the rows are shuffled.
    """
    extent = max(bounds[2] - bounds[0], bounds[3] - bounds[1], 1e-12)
    cents = np.array([g.centroid.coords[0] for g in geometries], dtype=float)
    # Rounding to a millionth of the map extent turns tiny numerical differences into equal keys.
    key = np.round((cents - np.array(bounds[:2])) / extent * 1e6)
    area = np.round(np.array([g.area for g in geometries]) / max(sum(g.area for g in geometries), 1e-300) * 1e6)
    # np.lexsort sorts by the last key first: x, then y, then area.
    return np.lexsort((area, key[:, 1], key[:, 0])).astype(np.intp)


def _split_capacity(areas: NDArray[np.floating], k: int) -> NDArray[np.intp]:
    """Split *k* tiles over parts in proportion to their areas; the first part keeps at least one.

    Example: 5 tiles over parts with areas 6, 3 and 1 give exact shares 3, 1.5
    and 0.5. The whole numbers 3, 1 and 0 add up to 4, and the one remaining tile
    goes to the part with the largest fraction left over (1.5 has 0.5, 0.5
    has 0.5; the first of equals wins), giving 3, 2 and 0. A part with a
    capacity of 0 gets no tiles.
    """
    caps = np.zeros(len(areas), dtype=np.intp)
    if k <= 1 or len(areas) == 1:
        caps[0] = k
        return caps
    share = k * areas / areas.sum()  # the exact, fractional share of each part
    caps = np.floor(share).astype(np.intp)  # start with the whole numbers
    caps[0] = max(caps[0], 1)  # the main part always keeps a tile
    while caps.sum() < k:  # hand out the remaining tiles by the largest fraction left over
        caps[int(np.argmax(share - caps))] += 1
    while caps.sum() > k and (caps > 1).any():  # the rule for the main part may have added one too many
        caps[int(np.argmax(np.where(caps > 1, caps - share, -np.inf)))] -= 1
    return caps


def _split_into_pieces(
    unit_geom: list,
    unit_cap: NDArray[np.intp],
    order: NDArray[np.intp],
    step: float,
    close: Callable[[shapely.Geometry, list], list[bool]] | None = None,
    union: Callable[[list], Any] = shapely.union_all,
) -> tuple[list, list[int], list[int]]:
    """Pieces of the units, in the order of *order*: shape, tile capacity and unit of each piece.

    The parts of a unit that receive tiles form its pieces. A part within one tile step of the main part joins it;
    remote parts receive a share of the unit's tiles that rounds to at least one. *close(main, parts)* says which of
    the parts are within one tile step of *main*; the default measures the distance in the plane.
    """
    piece_geom: list = []
    piece_cap: list[int] = []
    piece_unit: list[int] = []
    for u in order.tolist():
        if unit_cap[u] == 0:
            continue
        parts = sorted(getattr(unit_geom[u], "geoms", [unit_geom[u]]), key=_part_key)
        parts = [p for p in parts if not p.is_empty]
        main = parts[0]
        near = [p.distance(main) < step for p in parts] if close is None else close(main, parts)
        core = [p for p, is_near in zip(parts, near, strict=True) if is_near]
        remote = [p for p in parts if all(p is not q for q in core)]
        shapes = [union(core), *remote]
        caps = _split_capacity(np.array([s.area for s in shapes]), int(unit_cap[u]))
        for shape, cap in zip(shapes, caps.tolist(), strict=True):
            if cap > 0:
                piece_geom.append(shape)
                piece_cap.append(cap)
                piece_unit.append(u)
    return piece_geom, piece_cap, piece_unit


class TileLayout(Layout):
    """Layout that gives every region tiles of a lattice.

    With one tile per region and no grouping, a linear assignment places the
    regions by their position and by the land under the tiles, and seeded
    simulated annealing improves it: it keeps neighbors in contact and close
    to their direction, avoids contacts that the input does not have, keeps
    the coast of coastal regions open, avoids enclosed unused tiles over land
    and keeps each land mass in one piece. Small land masses that lie close
    together may touch each other. None of this is guaranteed. With a
    ``compactness`` above 0 or a ``components`` other than ``"separate"``, the
    allocation described below runs first, and each region may use only the
    allowed tiles of its own land mass.

    With ``tile_count`` or ``group_by``, the layout first allocates the tiles
    it may use: the silhouette of each land mass, with a number of tiles set by
    ``compactness``. It then assigns tiles to regions or groups by exact
    optimal transport with a reserve that takes the unused tiles, so that each
    gets exactly its tile count and stays near its geometry. Regions use only
    tiles of their own land mass. A region with parts far from its main part
    receives a share of its tile count for each remote part when the share
    rounds to a whole tile. A swap search and chain moves, repeated while they
    help, keep each region or group in one piece. Within a group, tiles go to
    the group's geometries by matching their centroids, after fitting the
    centroids to the tiles by translation and uniform scaling.

    An adjacency matrix supplied to :func:`create_layout` is used with one
    tile per region. Its nonzero pairs, in either direction, replace the
    neighbor pairs derived from the geometries. The value of a pair is the
    larger of its two entries, between 0 and 1; its weight rises from 1 to 4
    in proportion to the value up to 0.25, and is 4 above it. A pair
    that alone connects two groups of regions weighs 10. Directions, coasts
    and land masses still come from the geometries. With ``group_by``, groups
    are placed without the matrix; the members of each group then exchange
    tiles to keep supplied pairs in contact, within and across groups, while
    staying near their matched tiles. With ``tile_count`` other than 1 the
    matrix is ignored with a warning.

    Parameters
    ----------
    options : TileLayoutOptions, optional
        Full options object (positional only). Defaults to TileLayoutOptions().
    **kwargs
        Individual option overrides applied on top of *options*.

    Examples
    --------
    >>> layout = TileLayout()
    >>> layout = TileLayout(compactness=0.5, pre_morph=True)

    Notes
    -----
    Time and memory grow with the number of regions times the number of
    lattice tiles, and with ``tile_count`` or ``group_by`` with the square of
    the number of usable tiles; the layout warns when those dense matrices are
    estimated to exceed 2 GB. The lattice covers the whole map, so regions that
    are very small for the extent of the map need many tiles: more than about
    200,000 (the area of the map window over the area of a tile) raise
    ``ValueError``; a larger ``tile_scale`` gives fewer tiles. The result does not depend on the order of the
    input rows. The lattice window follows the geometries; with data in a
    projected coordinate system, only tiles within the area that the projection
    covers are used. The symbols of the
    result follow the order of the input rows, the tiles of one region
    follow each other in tile order; ``group_index`` is the ``group_by`` group,
    or with ``tile_count`` the region.

    The default tile has the area that makes the tiles cover the input: the
    area of the geometries divided by the number of tiles. It does not depend
    on the symbol sizes or on ``size_reference``. Every symbol is drawn in
    its tile at the area the pipeline computed for it (``LayoutData.sizes``
    holds the radii of the circles with those areas), so the area of a symbol
    relative to the area of its tile is what ``size_reference`` sets. With
    ``"max"``, the default of this layout, the largest symbol has the area of
    a tile and fills it; with a number, a symbol of that value does. With
    ``"mean"`` the symbol areas sum to the area of the geometries; when the
    sizes differ, the largest symbols are larger than
    their tiles. With ``tile_count``, ``tile_size_expansion="shared"`` gives
    each symbol of a region with k tiles ``1 / k`` of the area (``1 / sqrt(k)``
    of the radius) of the symbol of a region with one tile. A ``tile_scale``
    other than 1 changes the areas of the tiles and of the symbols together, so
    the area of a symbol relative to its tile does not change.

    ``distance_tolerance`` and ``adjacency_mode`` are arguments of the pipeline
    for every layout. They build the adjacency matrix stored on the result and
    used by ``pre_scale``; they do not change where this layout places symbols.

    On the sphere (``projection="sphere"``, and ``"auto"`` for data that covers
    too much of the earth for one local projection) the tiles are tiles of a
    grid of the whole earth, with edges along great circles and nearly equal
    areas. ``tiling="hexagon"`` gives a grid of
    ``10 * (m * m + m * n + n * n) + 2`` tiles for whole numbers ``m >= n >= 0``:
    12 pentagons, with one on each pole, and hexagons. ``tiling="square"``
    gives a cube sphere of ``6 * k * k`` four-sided tiles for a whole number
    ``k``: the faces of a cube, each cut into ``k`` by ``k`` tiles, with a pole
    in the middle of two of them. Neighbors are tiles that share an edge. Four
    tiles meet at each corner of a tile, except at the 8 corners of the cube,
    at latitudes 35 north and south, where three do; tiles are turned against
    north by up to 45 degrees around the poles. ``tile_scale`` sets the number
    of tiles and ``rotation`` turns the grid about the polar axis: what is on
    the poles stays in place, and the hexagon grid repeats every 72 degrees,
    the square grid every 90. The assignment is as in the plane, with
    great-circle distances, neighbors across longitude 180, and the coast term
    with a direction at each tile; only the push of regions along straight
    lines of the lattice is left out, since the sphere has no direction that
    all tiles share. ``tile_count``, ``group_by``, ``compactness`` and
    ``components`` work as in the plane (``"connected"`` and ``"spaced"`` set
    a land mass against the block of the largest one on the side of its
    position, along great circles); a region or group of several separate
    parts, such as an island group, gets tiles near each part, and the parts
    of a region that lie across longitude 180 count as one. The default
    ``compactness`` with one tile per region, and for point input, is 0. Each
    symbol is the shape of its tile, drawn in the equal-area projection
    centered on it (``restyle(symbol="square")`` draws squares that are
    north-up), and ``tiles_gdf`` and ``regions_gdf`` are in longitude and
    latitude. ``offset`` and a tiling other than the hexagon and square raise
    ``ValueError``. The grid has at most 6,000 tiles (5,766 of squares):
    regions that need more raise ``ValueError`` with ``"sphere"``, and are
    computed in the Equal Earth projection, with a warning, with ``"auto"``.
    ``to_tilegram`` of the result writes a sphere lattice with every tile of
    the grid. ``pre_morph`` deforms the regions by a flow cartogram on the
    sphere (``projection="sphere"`` of the flow cartogram), with each region's
    area in proportion to its tile count, before the assignment.

    Tiles for the population of European countries, in units of 20 million
    people, on the sphere:

    >>> from carto_flow import create_symbol_cartogram
    >>> from carto_flow.data import load_world
    >>> world = load_world()
    >>> europe = world[world["continent"] == "Europe"].copy()
    >>> europe["tiles"] = (europe["pop_est"] // 20_000_000 + 1).astype(int)
    >>> result = create_symbol_cartogram(
    ...     europe, "pop_est", layout="tiles", projection="sphere", tile_count="tiles", show_progress=False
    ... )
    >>> regions = result.layout_result.regions_gdf
    >>> bool((regions["tile_count"] == regions["target_count"]).all())
    True
    """

    supports_group_by = True
    supports_sphere = True
    default_size_reference: ClassVar[Literal["max", "mean"]] = "max"
    # The regions of the layout are polygons: for point input, cells or disks.
    needs_point_polygons: ClassVar[bool] = True

    def options_unsupported_on_sphere(self) -> list[str]:
        from ._on_sphere import unsupported_options

        return unsupported_options(self._options)

    def __init__(self, options: TileLayoutOptions | None = None, /, **kwargs) -> None:
        if options is None:
            options = TileLayoutOptions()
        self._options = _apply_kwargs_to_options(options, kwargs)
        self._options.validate()

    def _compute(self, data: LayoutData, show_progress: bool = True, save_history: bool = False) -> LayoutResult:
        """Allocate and assign tiles and return the result.

        The steps, in order:

        1. Read the input: tile counts, groups, and a user-supplied adjacency.
        2. Build the lattice: choose the tile size so that a tile has the mean
           area of a needed tile, and lay the tiling over the map window.
        3. Split units into pieces and find the land parts of the map.
        4. Choose the tiles. One tile per region and no groups: a linear
           assignment improved by annealing (``assign_single``). Otherwise:
           allocate the usable tiles, give them to the pieces by optimal
           transport, and repair split groups.
        5. Hand the tiles of each unit to its member regions.
        6. Build the result: tiles, regions, transforms and metrics.

        Parameters
        ----------
        data : LayoutData
            Preprocessed layout data.
        show_progress : bool
            Print one line per phase (and the pre-morph progress with ``pre_morph``).
        save_history : bool
            Not used.

        Returns
        -------
        LayoutResult
            A :class:`TileLayoutResult`.
        """
        if data.point_input and self._options.pre_morph:
            raise ValueError("pre_morph is not supported for point input: the points have no area to deform")
        if data.projection == "sphere":
            from ._on_sphere import compute_on_sphere

            return compute_on_sphere(self._options, data, show_progress)

        from carto_flow.geo_utils.contiguity import split_groups

        from ...tiling import resolve_tiling
        from ._allocation import allocate_tiles, allocation_size, land_parts
        from ._assignment import (
            FORBIDDEN,
            RESERVE,
            assign_groups,
            group_cost,
            hand_to_members,
            neighbor_lists,
            tile_step,
            warn_defects,
        )
        from ._lattice import Lattice, lift
        from ._links import arrange_in_groups, link_strengths
        from ._metrics import occupancy_metrics
        from ._single import assign_single

        # --- 1. Input -------------------------------------------------------------------------
        opts = self._options
        source_gdf = data.source_gdf
        geometries = list(shapely.make_valid(np.asarray(list(source_gdf.geometry), dtype=object)))
        n_geoms = len(geometries)
        # Tiles wanted per region: the tile_count column, or one each. `n` is the total.
        counts = (data.counts_G if data.counts_G is not None else np.ones(n_geoms)).astype(np.intp)
        n = int(counts.sum())
        if n == 0:
            raise ValueError("TileLayout needs at least one tile to place")

        # Neighbor pairs supplied by the user; they describe regions, so they need one tile per region.
        links = None
        if data.user_adjacency:
            if np.all(counts == 1):
                links = link_strengths(data.adjacency, n_geoms)
            else:
                warnings.warn(
                    "the supplied adjacency is ignored: TileLayout uses it only with one tile per region, "
                    "not with tile_count",
                    UserWarning,
                    stacklevel=3,
                )

        # Units: the geometries themselves, or the groups of group_by. `unit_of_geom[i]` is the
        # unit of region i, `unit_cap[u]` the tiles that unit u needs and `unit_geom[u]` its shape.
        if data.group_ids_G is not None:
            _, unit_of_geom = np.unique(data.group_ids_G, return_inverse=True)
        else:
            unit_of_geom = np.arange(n_geoms)
        unit_of_geom = unit_of_geom.astype(np.intp)
        n_units = int(unit_of_geom.max()) + 1
        unit_cap = np.bincount(unit_of_geom, weights=counts, minlength=n_units).astype(np.intp)
        unit_geom = [
            shapely.union_all([geometries[i] for i in np.flatnonzero(unit_of_geom == u)]) for u in range(n_units)
        ]

        # --- 2. Lattice -----------------------------------------------------------------------
        # The default tile has the area that makes the n tiles cover the input: the total area of the
        # geometries divided by n. It does not depend on the symbol sizes or on `size_reference`.
        # `tile_scale` multiplies that area. `unit_area` is the area of a tile of size 1 (it depends on
        # the tiling), so the tile size, a length, that gives the wanted area is sqrt(tile_area / unit_area).
        tiling_obj = _orient_tiling(resolve_tiling(opts.tiling), opts.rotation, opts.offset)
        # Point input covers its boundary whatever the shapes of the points are.
        covered = data.total_area if data.total_area is not None else math.fsum(g.area for g in unit_geom)
        coverage_area = covered / n
        # Radius of the circle with the coverage area. A symbol of this radius fills a tile with
        # `tile_scale` 1; see the symbol sizes in step 6.
        coverage_radius = math.sqrt(coverage_area / math.pi)
        tile_area = opts.tile_scale * coverage_area
        probe = tiling_obj.generate(bounds=(-1.0, -1.0, 1.0, 1.0), tile_size=1.0)
        unit_area = probe.canonical_tile.area / probe.tile_size**2
        tile_size = float(np.sqrt(tile_area / unit_area))
        minx, miny, maxx, maxy = data.bounds
        width, height = maxx - minx, maxy - miny
        # The window must hold at least twice the needed tiles, so that tiles can move outward
        # from the outline; if it is smaller it is enlarged about its center.
        needed = 2.0 * n * tile_area
        if width * height < needed:
            grow = float(np.sqrt(needed / (width * height)))
            cx, cy = (minx + maxx) / 2, (miny + maxy) / 2
            minx, maxx = cx - width * grow / 2, cx + width * grow / 2
            miny, maxy = cy - height * grow / 2, cy + height * grow / 2
        estimate = (maxx - minx) * (maxy - miny) / tile_area
        _check_lattice_size(estimate, opts.tile_scale)
        tiling_result = tiling_obj.generate(bounds=(minx, miny, maxx, maxy), tile_size=tile_size)
        tiling_result = _on_the_map(tiling_result, source_gdf.crs)
        centers = np.asarray(tiling_result.centers, dtype=float)
        n_lattice = len(centers)
        if n_lattice < n:
            raise ValueError(
                f"The lattice window has {n_lattice} tiles for {n} needed. Where the regions fill the map of their "
                "projection, smaller tiles leave room: use a tile_scale below 1 (an option of TileLayout)."
            )
        if show_progress:
            print(f"[tiles] lattice: {n_lattice} tiles for {n} needed")
        nbrs = neighbor_lists(tiling_result.adjacency)  # neighbor tiles of every tile
        lattice = Lattice.planar(centers, nbrs)
        step = tile_step(centers)  # distance between neighboring tile centers

        # --- 3. Pieces and land parts -----------------------------------------------------------
        # Canonical order of the units (by position, then area) so that the result does not depend on row order.
        unit_order = _canonical_order(unit_geom, data.bounds)
        geom_rank = np.empty(n_geoms, dtype=np.intp)
        geom_rank[_canonical_order(geometries, data.bounds)] = np.arange(n_geoms)

        # Pieces: the parts of a unit that receive tiles. A part within one tile of the main part joins it;
        # remote parts receive a share of the unit's tiles that rounds to at least one.
        piece_geom, piece_cap, piece_unit = _split_into_pieces(unit_geom, unit_cap, unit_order, step)
        n_pieces = len(piece_geom)
        capacity = np.array(piece_cap, dtype=np.intp)
        piece_unit_arr = np.array(piece_unit, dtype=np.intp)

        # Land parts of the input geometries; outlines for the silhouette come from the working geometries.
        # `working` are the shapes the tiles are drawn to: the pieces, or their pre-morphed versions.
        working, morphed = self._working_geometries(piece_geom, capacity, show_progress)
        parts, piece_part = land_parts(piece_geom)
        # Tiles each land part needs, and the parts renumbered so that the part that needs most is 0.
        need = np.bincount(piece_part, weights=capacity, minlength=len(parts)).astype(np.intp)
        order = np.argsort(-need, kind="stable")
        rank = np.empty_like(order)
        rank[order] = np.arange(len(order))
        piece_part = rank[piece_part]
        need = need[order]
        outlines = []
        for j in range(len(parts)):
            shapes_j = [working[p] for p in np.flatnonzero(piece_part == j)]
            outline = shapely.union_all(shapes_j).buffer(0)
            outlines.append(outline if not outline.is_empty else parts[order[j]])

        _warn_far_parts(geometries, step)

        if show_progress:
            print(f"[tiles] assigning {n} tile(s) to {n_geoms} region(s)")

        # --- 4. Choose the tiles ----------------------------------------------------------------
        # `label[t]` is the piece on lattice tile t, RESERVE for an unused tile. `allowed` are the
        # tiles the layout may use, and `cost` (transport path only) the cost of each tile for each piece.
        # The "plain" case has one tile per region, no groups and no split regions. By default it needs no
        # allocation: every lattice tile is a candidate and the annealing decides. `compactness` and
        # `components` can ask for the allocation, which then limits the candidates of each region.
        plain = data.group_ids_G is None and bool(np.all(capacity == 1)) and n_pieces == n_geoms
        cost: NDArray[np.float64] | None = None
        label: NDArray[np.intp]
        allowed: NDArray[np.intp]
        if plain:
            _warn_single(n_pieces, n_lattice)
            # The default compactness of this case is 0, which uses the whole lattice. With 0 and "separate"
            # components the allocation would only label each tile with a land part, so it is skipped and
            # `usable` stays None: every region may take every tile.
            # Otherwise the allocation chooses the allowed tiles, as in the transport case below.
            # `usable[r, t]` is True when tile t is allowed and belongs to the land part of piece r, so a
            # region never takes a tile of another land part or a tile outside the allowed set.
            default_compactness = 1.0 if data.point_input else 0.0
            compactness = default_compactness if opts.compactness is None else opts.compactness
            usable = None
            allowed = np.arange(n_lattice, dtype=np.intp)
            if compactness > 0 or opts.components != "separate":
                size = allocation_size(n, n_lattice, compactness)
                allocation = allocate_tiles(outlines, need, centers, tiling_result.adjacency, size, opts.components)
                allowed = allocation.tiles
                usable = np.zeros((n_pieces, n_lattice), dtype=bool)
                usable[:, allowed] = allocation.part_of_tile[allowed][None, :] == piece_part[:, None]
            tile_of = assign_single(
                piece_geom,
                working,
                piece_part,
                lattice,
                tiling_result.polygons,
                step,
                None if links is None else links[np.ix_(piece_unit_arr, piece_unit_arr)],
                usable,
            )
            label = np.full(n_lattice, RESERVE, dtype=np.intp)
            label[tile_of] = np.arange(n_pieces)
        else:
            # Default compactness of this case: 0.75, and 1 for point input, whose boundary is the area to fill.
            default_compactness = 1.0 if data.point_input else 0.75
            size = allocation_size(n, n_lattice, default_compactness if opts.compactness is None else opts.compactness)
            allocation = allocate_tiles(outlines, need, centers, tiling_result.adjacency, size, opts.components)
            allowed = allocation.tiles

            _warn_dense(n_pieces, len(allowed), n_lattice)

            # Transport of the allowed tiles to the pieces, restricted to the land part of each piece:
            # a tile that the allocation gave to another land part costs FORBIDDEN, so a piece never
            # takes it (unless there is no other way, which triggers a warning below).
            cost = np.full((n_pieces, n_lattice), FORBIDDEN)
            foreign = allocation.part_of_tile[allowed][None, :] != piece_part[:, None]
            cost[:, allowed] = group_cost(working, centers[allowed], step) + foreign * FORBIDDEN
            label = assign_groups(cost, capacity, allowed, lattice, step)
        warn_defects(label, cost, n_pieces, nbrs, stacklevel=4)

        # --- 5. Tiles of each unit go to its geometries ---------------------------------------------
        # `assignment[t]` is the region on lattice tile t, or -1.
        assignment = hand_to_members(
            label,
            piece_unit_arr,
            unit_of_geom,
            geom_rank,
            lambda members, tiles: self._match_members(members, counts, geometries, centers[tiles], tiles),
        )
        if links is not None and data.group_ids_G is not None:
            # With a grouping and one tile per region, the supplied pairs arrange the members of each group.
            position = lift(np.array([g.centroid.coords[0] for g in geometries], dtype=float))
            arrange_in_groups(assignment, geom_rank, unit_of_geom, links, position, lattice, step)

        if show_progress:
            print("[tiles] building the result")

        # --- 6. Result --------------------------------------------------------------------------
        # The symbols, and the rows of tiles_gdf, follow the input row order: output_tiles lists the
        # used tiles by region, and the tiles of one region by tile index. Sorting the used tiles
        # by the region they belong to (a stable sort keeps the tile order) gives that order.
        taken = np.flatnonzero(assignment >= 0)
        output_tiles = taken[np.argsort(assignment[taken], kind="stable")].tolist()
        # Symbol size of each geometry: all tiles of a geometry share one size. `data.sizes` has one
        # entry per tile with `tile_count` (`source_indices` gives the geometry of each) and one per
        # geometry otherwise. They are radii in the units of the input, set by the `size` column,
        # `size_reference` and `tile_size_expansion`. A symbol is drawn at its radius divided by
        # the coverage radius, as a fraction of the radius of its tile (its area is the square of that
        # fraction times the tile area). So with "max" the largest symbol fills its tile, with "mean"
        # symbols can be larger than their tiles, and with a `tile_scale` other than 1 the symbols grow
        # and shrink with the tile: the fraction does not change.
        # Without a positive size every symbol fills its tile.
        symbol_sizes = np.zeros(n_geoms)
        symbol_sizes[data.source_indices if data.source_indices is not None else slice(None)] = data.sizes
        tiles_gdf, regions_gdf = _build_geodataframes(
            assignment,
            output_tiles,
            tiling_result,
            float(tiling_result.tile_size),
            counts,
            source_gdf,
            data.group_ids_G,
        )
        transforms, src_idx = _build_transforms(
            assignment,
            output_tiles,
            tiling_result,
            _tile_shares(symbol_sizes, coverage_radius, opts.spacing),
            reference_size=1.0,
        )
        crs = source_gdf.crs.to_wkt() if source_gdf.crs is not None else None
        per_region = np.bincount(assignment[assignment >= 0], minlength=n_geoms)
        regions_correct = int(np.sum(per_region == counts))
        n_split, n_stray = split_groups(label, n_pieces, nbrs)
        n_pockets, n_holes, n_land_holes = occupancy_metrics(
            label >= 0, nbrs, tiling_result.polygons, shapely.union_all(geometries)
        )
        metrics = AlgorithmMetrics(
            converged=regions_correct == n_geoms and n_split == 0,
            iterations=1,
            final_overlaps=0,
            algorithm=TileMetrics(
                tiling=opts.tiling if isinstance(opts.tiling, str) else type(tiling_obj).__name__,
                tile_size=float(tiling_result.tile_size),
                n_tiles=n_lattice,
                n_allowed=len(allowed),
                n_parts=len(parts),
                regions_correct=regions_correct,
                regions_total=n_geoms,
                n_split_groups=n_split,
                n_stray_tiles=n_stray,
                n_pockets=n_pockets,
                n_holes=n_holes,
                n_land_holes=n_land_holes,
                pre_morphed=morphed,
            ),
        )
        # Group label of each symbol: the group_by group, or with tile_count the region (its own group).
        group_ids = None
        if data.group_ids_G is not None:
            group_ids = data.group_ids_G[src_idx]
        elif data.source_indices is not None:
            group_ids = src_idx.copy()
        return TileLayoutResult(
            canonical_symbol=tiling_obj.canonical_symbol(),
            transforms=transforms,
            base_size=float(tiling_obj.symbol_size_for_tile_size(tiling_result.tile_size)),
            positions=data.geometry_positions if data.geometry_positions is not None else data.positions,
            sizes=data.sizes,
            adjacency=data.adjacency,
            bounds=data.bounds,
            crs=crs,
            metrics=metrics,
            tiling_result=tiling_result,
            assignments=np.array(output_tiles, dtype=np.intp),
            tiles_gdf=tiles_gdf,
            regions_gdf=regions_gdf,
            counts=counts,
            allowed_tile_indices=allowed,
            _size_column=data._size_column,
            _sizing=None
            if data._sizing is None
            else dataclasses.replace(data._sizing, coverage_radius=coverage_radius, spacing=opts.spacing),
            _group_values=data._group_values,
            valid_mask=data.valid_mask,
            source_indices=src_idx,
            group_ids=group_ids,
        )

    def _working_geometries(
        self, pieces: list, capacity: NDArray[np.intp], show_progress: bool = False
    ) -> tuple[list, bool]:
        """Geometries the assignment draws tiles to (the pieces, or their flow cartogram) and whether they are morphed.

        With ``pre_morph`` the pieces are first deformed by a flow cartogram so
        that the area of each is in proportion to its tile count. Regions then sit
        nearer to the places where their tiles will be, which helps when the sizes
        differ a lot. The land parts and the usable tiles still come from the
        undeformed input. A piece of zero area (a region that ``pre_scale`` collapsed)
        has no area to grow, so it enters the flow cartogram with a count of zero and
        stays a point.
        """
        if not self._options.pre_morph or len(pieces) < 2:
            return list(pieces), False
        from ._premorph import morph_pieces

        return morph_pieces(pieces, capacity, self._options.morph_options, show_progress, stacklevel=5)

    @staticmethod
    def _match_members(
        members: NDArray[np.intp],
        counts: NDArray[np.intp],
        geometries: list,
        tile_centers: NDArray[np.floating],
        tiles: NDArray[np.intp],
    ) -> NDArray[np.intp]:
        """Geometry of each tile of a group; see :func:`match_members`. The members lie at their centroids."""
        cents = np.array([geometries[i].centroid.coords[0] for i in members], dtype=float)
        return match_members(members, counts, cents, tile_centers)
