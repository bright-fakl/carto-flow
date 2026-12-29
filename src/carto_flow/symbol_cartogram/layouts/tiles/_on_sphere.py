"""The tile layout on the sphere (``projection="sphere"``): tiles of a hexagon or square grid of the sphere.

The tile solver (``_single.py``, ``_anneal.py``, ``_assignment.py``) works on a lattice description and needs nothing
else of the surface the tiles lie on. This module supplies the lattice (:mod:`._sphere_grid`) and the input of the
solver for regions on the sphere: positions as unit vectors, neighbors that include the regions across longitude 180,
great-circle distances between regions, the coast of a region with a tangent direction, and the land under a tile from
sample points. The straight-line push of the annealing is off on the sphere: no direction is shared by all tiles.

With one tile per region the annealing places the regions (``solve_problem``). With ``tile_count`` or ``group_by``
the allocation of usable tiles, the transport of tiles to the parts of a region or group, and the repair of split
groups are those of the plane (``_allocation.py``, ``_assignment.py``); this module supplies what depends on the
surface: the distance from a tile to a region, the order of the tiles of a land mass, the parts of a region that lie
near its main part, and the members of a group fitted to its tiles.

The regions are shapes of the sphere (``data.shapes``, :mod:`.._shapes`); the tiles are
placed with unit vectors and drawn as in :mod:`..._sphere`: every tile is a polygon in the equal-area projection
centered on it, and the result is converted to longitude and latitude.
"""

from __future__ import annotations

import dataclasses
import math
import warnings
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import geopandas as gpd
import numpy as np
import pyproj
import shapely
from numpy.typing import NDArray
from scipy.sparse import csr_array
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from carto_flow.geo_utils.contiguity import FORBIDDEN, RESERVE, match_members, split_groups

from ....geo_utils.plane import RADIUS
from ....geo_utils.sphere import DEFAULT_DENSIFY, _convert, _unit_vectors
from ..._tilegram_read import sphere_tile_vectors
from .._shapes import SphereShape, azimuthal, bordering_pairs, near_pairs, touching_labels
from ..layout_result import AlgorithmMetrics, Transform
from ._allocation import Allocation, allocate_tiles, allocation_size
from ._assignment import (
    assign_groups,
    hand_to_members,
    warn_defects,
)
from ._links import arrange_in_groups, link_strengths
from ._output import _tile_shares
from ._premorph import morph_pieces
from ._single import _COAST_SAMPLES, _group_islands, _Problem, solve_problem
from ._sphere_grid import (
    TILINGS,
    SphereGrid,
    build_grid,
    grid_indices,
    max_minimum,
    tile_count,
)

if TYPE_CHECKING:
    from ..data_prep import LayoutData
    from ..layout_result import TileLayoutResult

_WGS84 = pyproj.CRS.from_epsg(4326)
_EARTH_BOUNDS = (-180.0, -90.0, 180.0, 90.0)
_MAX_TILES = 6000  # most tiles of the grid; the solver holds a matrix of the touching tiles
_EDGE_ARC = 0.02  # longest arc, in radians, between two points of the outline of a tile
_ON_POLE = 1e-9  # a corner is on a pole if its unit vector is this close to the polar axis
_MERGE_PRECISION = 1e-3  # grid in degrees (about 100 m) on which the tiles of a region are joined: shared edges meet
_COAST_SPACING = 0.02  # spacing of the outline points that the coast samples are compared with, in tile steps
_COAST_ALONGSIDE = 0.05  # arc in tile steps within which another region runs alongside (as in the plane)
_BOUNDARY_ARC = 0.1  # spacing of the points of a region outline, as a share of the distance between tiles


def unsupported_options(options: Any) -> list[str]:
    """Names of the options and arguments of the tile layout that it does not support on the sphere."""
    given = [
        ("offset", tuple(float(v) for v in options.offset) != (0.0, 0.0)),
        ("a tiling other than 'hexagon' or 'square'", grid_tiling(options.tiling) is None),
    ]
    return [name for name, used in given if used]


def grid_tiling(tiling: Any) -> str | None:
    """The shape of the sphere grid for the tiling option of the layout, or None if the sphere has no such grid."""
    from ...tiling import resolve_tiling

    kind = type(resolve_tiling(tiling))
    return next((name for name in TILINGS if type(resolve_tiling(name)) is kind), None)


class SphereGridTooSmall(ValueError):
    """The regions need more tiles than the largest grid of the sphere has.

    ``reason`` says how many, for a message of its own.
    """

    def __init__(self, message: str, wanted: int) -> None:
        super().__init__(message)
        self.reason = f"the grid of the sphere would need {wanted} tiles, and at most {_MAX_TILES} are supported"


def choose_grid(data: LayoutData, tile_scale: float, n: int, tiling: str = "hexagon") -> tuple[int, int]:
    """Indices of the grid: the smallest with at least as many tiles as the earth holds of ``tile_scale`` tile areas.

    A tile has ``tile_scale`` times the mean area of a needed tile (the area of the input divided by the *n* tiles
    needed); the grid has at least that many tiles to cover the sphere, and at least *n*.
    """
    area = math.fsum(g.area for g in data.shapes or [])
    if not area > 0:
        raise ValueError("the regions have no area")
    wanted = max(n, math.ceil(4.0 * math.pi * RADIUS**2 * n / (tile_scale * area)))
    indices = grid_indices(wanted, tiling)
    if wanted > max_minimum(_MAX_TILES, tiling):
        wanted = wanted if wanted > _MAX_TILES else tile_count(*indices, tiling)
        raise SphereGridTooSmall(
            f"projection='sphere': the grid covers the whole earth and its tile size follows the mean area of the "
            f"regions, so regions that cover only a small part of the earth need {wanted} tiles, and at most "
            f"{_MAX_TILES} are supported. For regions in one part of the earth, use projection='auto' (it picks "
            "a local equal-area projection, with shapes within a few percent of the sphere for data within about "
            "30 degrees of its center). Or pass a larger tile_scale: fewer, larger tiles, with more space between "
            "regions. A cartogram result computed on the sphere is continued there with 'auto' or 'sphere': pass "
            "its to_geodataframe() instead.",
            wanted,
        )
    return indices


# ---------------------------------------------------------------------------
# The problem of the solver
# ---------------------------------------------------------------------------


def _unit(lonlat: NDArray) -> NDArray:
    return _unit_vectors(lonlat[:, 0], lonlat[:, 1])


def land_masses(regions: Sequence) -> NDArray[np.intp]:
    """Land mass of each region: regions that touch share one.

    The masses are numbered by their number of regions, largest first, then by area.
    """
    labels = touching_labels(regions)
    size = np.bincount(labels)
    area = np.bincount(labels, weights=np.array([g.area for g in regions]))
    order = np.lexsort((np.arange(len(size)), -area, -size))
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    return rank[labels].astype(np.intp)


def _fan_samples(grid: SphereGrid) -> tuple[NDArray, NDArray]:
    """Sample points of every tile, as unit vectors, and the tile of each.

    A tile is a fan of triangles from its center to its edges. Every triangle is cut into four of equal area by joining
    the middles of its sides, and the center of each of them is a sample point, so that the points weigh the area of
    the tile equally.
    """
    points, tile = [], []
    for t, (c, corners) in enumerate(zip(grid.centers, grid.corners, strict=True)):
        b, d = corners, np.roll(corners, -1, axis=0)
        a = np.broadcast_to(c, b.shape)
        ab, bd, da = (a + b) / 2, (b + d) / 2, (d + a) / 2
        for p, q, r in ((a, ab, da), (ab, b, bd), (da, bd, d), (ab, bd, da)):
            points.append((p + q + r) / 3.0)
        tile += [t] * (4 * len(corners))
    sample = np.vstack(points)
    return sample / np.linalg.norm(sample, axis=1, keepdims=True), np.array(tile, dtype=np.intp)


class _SphereProblem(_Problem):
    """The problem of the solver for regions on the sphere.

    *geometries* are the regions as shapes of the sphere and *vectors* their positions on the sphere;
    *working* are the shapes the tiles are drawn to (the regions by default, or their pre-morphed versions), and
    *grid* the tiles. Distances between regions are great-circle distances in radians, as the step is.
    """

    def __init__(
        self,
        geometries: list,
        part: NDArray[np.intp],
        grid: SphereGrid,
        links: NDArray[np.float64] | None,
        vectors: NDArray[np.float64],
        working: list | None = None,
    ) -> None:
        self._vectors = vectors
        self._input = geometries
        self._grid = grid
        self._near: NDArray[np.bool_] = np.zeros((len(geometries),) * 2, dtype=bool)
        super().__init__(
            geometries, geometries if working is None else working, part, grid.lattice(), [], grid.step, links
        )

    def _positions(self, geometries: list) -> NDArray[np.float64]:
        return self._vectors if geometries is self._input else _centers_of(geometries)

    def _bordering(self, geometries: list) -> list[tuple[int, int, float]]:
        return bordering_pairs(geometries)

    def _nearby(self, geometries: list, distance: float) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
        """Pairs of regions with outlines less than *distance* radians apart, measured over the sphere."""
        i, j = near_pairs(geometries, distance, _BOUNDARY_ARC * self.step)
        self._near[:] = False
        self._near[i, j] = True
        return i, j

    def _islands(self, geometries: list, part: NDArray[np.intp], step: float) -> NDArray[np.intp]:
        main = int(np.argmax(np.bincount(part)))
        small = [j for j in range(int(part.max()) + 1) if j != main]
        if not small:
            return np.full(len(part), -1, dtype=np.intp)
        member = np.zeros((len(part), int(part.max()) + 1))
        member[np.arange(len(part)), part] = 1.0
        near = (member.T @ self._near.astype(float) @ member) > 0  # land masses with regions near each other
        return _group_islands(part, small, near[np.ix_(small, small)])

    def _coasts(self, geometries: list, step: float) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Share of each outline without another region alongside, and the direction of it, as in the plane.

        The outline is sampled evenly by arc length; a sample is shared if the outline of another region lies within
        a small arc of it. The direction is a vector in the tangent plane at the position of the region, the mean of
        the directions to the samples of the coast.
        """
        n = len(geometries)
        found = [g.samples(_COAST_SPACING * step)[0] for g in geometries]
        owner = np.repeat(np.arange(n), [len(p) for p in found])
        tree = cKDTree(np.vstack(found))
        reach = 2.0 * math.sin(_COAST_ALONGSIDE * step / 2.0)
        fractions = (np.arange(_COAST_SAMPLES) + 0.5) / _COAST_SAMPLES
        share, direction = np.zeros(n), np.zeros((n, 3))
        for r, geometry in enumerate(geometries):
            samples = geometry.points_at(fractions)
            if samples is None:
                continue
            shared = np.array(
                [bool(np.any(owner[near] != r)) for near in tree.query_ball_point(samples, reach)], dtype=bool
            )
            share[r] = 1.0 - shared.mean()
            toward = samples[~shared] - np.outer(samples[~shared] @ self._vectors[r], self._vectors[r])
            length = np.linalg.norm(toward, axis=1)
            toward = toward[length > 1e-9] / length[length > 1e-9, None]
            total = toward.sum(axis=0)
            direction[r] = total / max(float(np.linalg.norm(total)), 1e-12)
        return share, direction

    def _cover(self, working: list, part: NDArray[np.intp], polygons: Sequence) -> NDArray[np.float64]:
        """Share of each tile over each land mass: the share of its sample points inside the regions of the mass."""
        return land_cover(self._grid, working, part)


def _inside(land: Sequence, vectors: NDArray) -> NDArray[np.bool_]:
    """Whether each unit vector lies in one of the shapes *land*."""
    return SphereShape.union(land).contains(vectors)


def land_cover(grid: SphereGrid, working: list, part: NDArray[np.intp]) -> NDArray[np.float64]:
    """Share of each tile of *grid* over each land mass, shape ``(land masses, tiles)``.

    *working* are the shapes of the regions and *part* the land mass of each.
    """
    sample, tile = _fan_samples(grid)
    cover = np.zeros((int(part.max()) + 1, len(grid.centers)))
    for j in range(cover.shape[0]):
        inside = _inside([working[i] for i in np.flatnonzero(part == j)], sample)
        cover[j] = np.bincount(tile, weights=inside, minlength=len(cover[j])) / np.bincount(
            tile, minlength=len(cover[j])
        )
    return cover


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------


def _lonlat(vectors: NDArray) -> NDArray:
    x, y, z = np.asarray(vectors, dtype=float).T
    return np.column_stack([np.degrees(np.arctan2(y, x)), np.degrees(np.arctan2(z, np.hypot(x, y)))])


def _laea(lon: float, lat: float) -> pyproj.Proj:
    return pyproj.Proj(f"+proj=laea +lat_0={lat} +lon_0={lon} +ellps=WGS84 +units=m +no_defs")


def _outline(corners: NDArray) -> NDArray:
    """The corners of a tile with points along its great-circle edges, closed, as unit vectors."""
    edges = []
    for a, b in zip(corners, np.roll(corners, -1, axis=0), strict=True):
        k = max(2, math.ceil(math.acos(float(np.clip(a @ b, -1.0, 1.0))) / _EDGE_ARC))
        s = np.linspace(0.0, 1.0, k, endpoint=False)[:, None]
        points = a * (1.0 - s) + b * s
        edges.append(points / np.linalg.norm(points, axis=1, keepdims=True))
    ring = np.vstack(edges)
    return np.vstack([ring, ring[:1]])


def _local_tile(lon: float, lat: float, corners: NDArray) -> shapely.Polygon:
    """The tile as a polygon in meters in the equal-area projection centered on its center (*lon*, *lat*)."""
    x, y = _laea(lon, lat)(*_lonlat(_outline(corners)).T)
    return shapely.Polygon(np.column_stack([x, y]))


def _tile_lonlat(lon: float, lat: float, local: shapely.Polygon, corners: NDArray) -> Any:
    """The tile in longitude and latitude, split at longitude 180, with a tile around a pole closed along it.

    *local* is the tile of :func:`_local_tile` and *corners* its corners. A tile with a corner on a pole is converted
    from the gnomonic projection instead, in which its edges are straight: near a pole, the equal-area projection is
    not exact enough to tell the longitude of an edge that ends there.
    """
    if (np.hypot(corners[:, 0], corners[:, 1]) < _ON_POLE).any():
        return _polar_tile_lonlat(_unit(np.array([[lon, lat]]))[0], corners)
    projection = _laea(lon, lat)

    def unproject(xy: NDArray) -> NDArray:
        x, y = np.resize(xy, (max(len(xy), 2), 2)).T
        return np.column_stack(projection(x, y, inverse=True))[: len(xy)]

    return _convert(shapely.segmentize(local, DEFAULT_DENSIFY), unproject, split=True)


def _polar_tile_lonlat(center: NDArray, corners: NDArray) -> Any:
    """A tile with a corner on a pole in longitude and latitude, by way of the gnomonic projection at its *center*."""
    east = np.cross([0.0, 0.0, 1.0], center)
    east /= np.linalg.norm(east)
    north = np.cross(center, east)
    flat = corners / (corners @ center)[:, None]
    plane = shapely.Polygon(np.column_stack([flat @ east, flat @ north]))

    def unproject(xy: NDArray) -> NDArray:
        return _lonlat(center + xy[:, :1] * east + xy[:, 1:] * north)

    return _convert(shapely.segmentize(plane, DEFAULT_DENSIFY / RADIUS), unproject, split=True)


def _result_tiles(result: TileLayoutResult) -> tuple[NDArray, list]:
    """The centers and corners (unit vectors) of every tile of *result*, used or not.

    Those of the grid of a computed layout, or of the lattice of a tilegram document.
    """
    if result.document is not None:
        return sphere_tile_vectors(result.document["lattice"])
    if result._grid is None:
        raise ValueError("Tiling data not available (the result holds no grid): compute the layout again.")
    grid = build_grid(*result._grid)
    return grid.centers, grid.corners


def grid_outlines(result: TileLayoutResult) -> list:
    """The outline of every tile of *result* as one ring in longitude and latitude, not split anywhere."""
    return [_lonlat(_outline(corners)) for corners in _result_tiles(result)[1]]


def grid_tiles(result: TileLayoutResult) -> list:
    """Every tile of *result*, used or not, in longitude and latitude, in the order of the grid or lattice."""
    centers, corners = _result_tiles(result)
    return [
        _tile_lonlat(lon, lat, _local_tile(lon, lat, c), c)
        for (lon, lat), c in zip(_lonlat(centers), corners, strict=True)
    ]


def draw_tiles(centers: NDArray, corners: list) -> tuple[list, list]:
    """The tiles with *centers* and *corners* (unit vectors): their symbols and their outlines.

    The symbol of a tile is its shape in meters in the equal-area projection centered on it; the outline is in longitude
    and latitude, split at longitude 180.
    """
    from ...symbols import _CenteredTileSymbol

    shapes, outlines = [], []
    for (lon, lat), c in zip(_lonlat(centers), corners, strict=True):
        local = _local_tile(lon, lat, c)
        shapes.append(_CenteredTileSymbol(local, (0.0, 0.0)))
        outlines.append(_tile_lonlat(lon, lat, local, c))
    return shapes, outlines


def tile_tables(
    outlines: list, region_of: NDArray[np.intp], counts: NDArray[np.intp], group_ids_G: NDArray | None, index: Any
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """The tables of the used tiles and of the regions, or of the groups with *group_ids_G*.

    *outlines* are the used tiles in longitude and latitude and *region_of* the region of each; *index* is that of the
    regions.
    """
    tiles_gdf = gpd.GeoDataFrame({"geometry_id": region_of.tolist()}, geometry=outlines, crs=_WGS84)
    n_geoms = len(counts)
    by_region: list[list] = [[] for _ in range(n_geoms)]
    for outline, g in zip(outlines, region_of.tolist(), strict=True):
        by_region[g].append(outline)
    if group_ids_G is not None:
        groups = np.unique(group_ids_G)
        members = [np.flatnonzero(group_ids_G == g) for g in groups]
        held = [[o for g in m.tolist() for o in by_region[g]] for m in members]
        columns: dict = {
            "tile_count": [len(x) for x in held],
            "target_count": [int(counts[m].sum()) for m in members],
            "group_id": groups.tolist(),
        }
        index = None
    else:
        held = by_region
        columns = {"tile_count": [len(x) for x in held], "target_count": counts.tolist()}
    regions_gdf = gpd.GeoDataFrame(columns, geometry=[_merged(x) if x else None for x in held], index=index, crs=_WGS84)
    return tiles_gdf, regions_gdf


# ---------------------------------------------------------------------------
# Tiles for the parts of regions and groups: what depends on the surface
# ---------------------------------------------------------------------------


def _centers_of(shapes: Sequence) -> NDArray:
    """Middle of each shape, as a unit vector."""
    return np.array([g.center for g in shapes])


def _angles(a: NDArray, b: NDArray) -> NDArray:
    """Great-circle angles between the unit vectors of *a* (k, 3) and one unit vector *b*."""
    return np.arccos(np.clip(a @ b, -1.0, 1.0))


def _close_parts(step: float) -> Any:
    """The test of ``_split_into_pieces`` for parts within *step* radians of the main part of a unit."""

    def close(main: SphereShape, parts: list) -> list[bool]:
        tree = cKDTree(main.samples(_BOUNDARY_ARC * step)[0])
        reach = 2.0 * math.sin(step / 2.0)
        found = []
        for part in parts:
            near, _ = tree.query(part.samples(_BOUNDARY_ARC * step)[0], distance_upper_bound=reach)
            found.append(bool(np.isfinite(near).any()))
        return found

    return close


def _piece_cost(pieces: list, positions: NDArray, tiles: NDArray, step: float, weight: float = 0.1) -> NDArray:
    """Cost of giving each of the *tiles* (unit vectors) to each piece, as ``group_cost`` on the plane.

    The squared distance in steps from the tile center to the piece (0 inside it), plus *weight* times the squared
    distance to its position. Distances are great-circle angles.
    """
    cost = np.zeros((len(pieces), len(tiles)))
    for i, piece in enumerate(pieces):
        outside = ~piece.contains(tiles)
        distance = np.zeros(len(tiles))
        if outside.any():
            chord, _ = cKDTree(piece.samples(_BOUNDARY_ARC * step)[0]).query(tiles[outside])
            distance[outside] = 2.0 * np.arcsin(np.clip(chord / 2.0, 0.0, 1.0))
        cost[i] = (distance / step) ** 2 + weight * (_angles(tiles, positions[i]) / step) ** 2
    return cost


def _turn(source: NDArray, target: NDArray) -> NDArray:
    """The rotation matrix that takes the unit vector *source* to the unit vector *target* along their great circle."""
    axis = np.cross(source, target)
    sin, cos = float(np.linalg.norm(axis)), float(source @ target)
    if sin < 1e-12:
        if cos > 0:
            return np.eye(3)
        # opposite points: a half turn about any axis perpendicular to them
        perpendicular = np.cross(source, [0.0, 0.0, 1.0] if abs(source[2]) < 0.9 else [1.0, 0.0, 0.0])
        perpendicular = perpendicular / np.linalg.norm(perpendicular)
        return 2.0 * np.outer(perpendicular, perpendicular) - np.eye(3)
    axis = axis / sin
    cross = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    return np.eye(3) + sin * cross + (1.0 - cos) * (cross @ cross)


def _tile_order(outlines: list, grid: SphereGrid, step: float) -> Any:
    """The order in which a land mass takes tiles, for ``allocate_tiles``: from deep inside its outline outward.

    Tiles are ordered by their signed great-circle distance to the outline (negative inside), so that the first tiles
    form a copy of the outline, shrunk or grown, whatever the extent of the land mass on the sphere. Ties go by the
    distance to the middle of the outline. A land mass placed at a point other than its own (set against the others
    with ``components``) is ordered as the outline carried there by the rotation along the great circle between the
    two points, which keeps its orientation.
    """
    centers = _centers_of(outlines)

    def rank(part: int, free: NDArray[np.intp], single: bool, anchor: NDArray) -> NDArray[np.intp]:
        points = outlines[part].samples(_BOUNDARY_ARC * step)[0]
        if np.array_equal(anchor, centers[part]):
            tiles = grid.centers[free]
        else:  # the tiles as seen from the land mass: carried back by the rotation that took it to the anchor
            tiles = grid.centers[free] @ _turn(centers[part], anchor)
        chord, _ = cKDTree(points).query(tiles)
        distance = 2.0 * np.arcsin(np.clip(chord / 2.0, 0.0, 1.0))
        inside = outlines[part].contains(tiles)
        middle = _angles(tiles, centers[part])
        if single:  # a land mass that needs one tile is smaller than a tile: the free tile nearest to it
            return np.lexsort((middle, np.where(inside, 0.0, distance))).astype(np.intp)
        return np.lexsort((middle, np.where(inside, -distance, distance))).astype(np.intp)

    return rank


def _fit_members(grid: SphereGrid, vectors: NDArray, counts: NDArray[np.intp]) -> Any:
    """The members of a group for its tiles, for ``hand_to_members``.

    The members at *vectors* are fitted to the tiles as on the plane, in the azimuthal projection centered on the
    middle of the tiles.
    """

    def fit(members: NDArray[np.intp], tiles: NDArray[np.intp]) -> NDArray[np.intp]:
        middle = grid.centers[tiles].sum(axis=0)
        middle = middle / max(float(np.linalg.norm(middle)), 1e-12)
        return match_members(
            members, counts, azimuthal(middle, vectors[members]), azimuthal(middle, grid.centers[tiles])
        )

    return fit


def _neighbors_matrix(grid: SphereGrid) -> csr_array:
    """Adjacency of the tiles as a sparse matrix."""
    rows = np.repeat(np.arange(len(grid.neighbors)), [len(x) for x in grid.neighbors])
    cols = np.fromiter((u for around in grid.neighbors for u in around), dtype=np.intp)
    return csr_array((np.ones(len(rows)), (rows, cols)), shape=(len(grid.neighbors),) * 2)


def _merged(outlines: list) -> Any:
    """The union of the outlines of neighboring tiles in longitude and latitude, without slivers along shared edges."""
    if len(outlines) == 1:
        return outlines[0]
    return shapely.union_all(shapely.set_precision(np.asarray(outlines, dtype=object), _MERGE_PRECISION))


# ---------------------------------------------------------------------------
# The layout
# ---------------------------------------------------------------------------


def _occupancy(used: NDArray[np.bool_], nbrs: list[list[int]], land_share: NDArray[np.float64]) -> tuple[int, int, int]:
    """Number of pockets, holes and land holes of the used tiles.

    A pocket is an unused tile with more than half of its neighbors used. A hole is an unused tile that is not in the
    largest connected set of unused tiles, so that used tiles enclose it. A land hole has more than half of its area
    over the input.
    """
    m = len(nbrs)
    k_pocket = max(len(x) for x in nbrs) // 2 + 1
    n_pockets = int(sum(1 for t in np.flatnonzero(~used) if sum(1 for u in nbrs[t] if used[u]) >= k_pocket))
    rows = [t for t in range(m) for u in nbrs[t] if not used[t] and not used[u]]
    cols = [u for t in range(m) for u in nbrs[t] if not used[t] and not used[u]]
    free = csr_array((np.ones(len(rows), dtype=bool), (rows, cols)), shape=(m, m))
    labels = connected_components(free, directed=False)[1]
    unused = np.flatnonzero(~used)
    if len(unused):
        outside = np.bincount(labels[unused]).argmax()
        holes = unused[labels[unused] != outside]
    else:
        holes = unused
    return n_pockets, len(holes), int(np.sum(land_share[holes] > 0.5))


def compute_on_sphere(options: Any, data: LayoutData, show_progress: bool = True) -> TileLayoutResult:
    """The tile layout of *data* on the sphere: tiles of a grid of the sphere for the regions or groups, as a result."""
    from ...tiling import resolve_tiling
    from .. import _sphere
    from ..layout_result import TileLayoutResult
    from . import TileMetrics, _canonical_order, _split_into_pieces, _warn_dense

    unsupported = unsupported_options(options)
    if unsupported:
        raise ValueError(
            f"projection='sphere': the tile layout on the sphere does not support {', '.join(unsupported)}"
        )

    # --- 1. Input -----------------------------------------------------------------------------
    regions = list(data.shapes or [])
    n_geoms = len(regions)
    counts = (data.counts_G if data.counts_G is not None else np.ones(n_geoms)).astype(np.intp)
    n = int(counts.sum())
    if n == 0:
        raise ValueError("TileLayout needs at least one tile to place")
    vectors = np.asarray(data.geometry_positions, dtype=float)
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
    # Units: the regions themselves, or the groups of group_by.
    if data.group_ids_G is not None:
        _, unit_of_geom = np.unique(data.group_ids_G, return_inverse=True)
    else:
        unit_of_geom = np.arange(n_geoms)
    unit_of_geom = unit_of_geom.astype(np.intp)
    n_units = int(unit_of_geom.max()) + 1
    unit_cap = np.bincount(unit_of_geom, weights=counts, minlength=n_units).astype(np.intp)
    unit_geom = [SphereShape.union([regions[i] for i in np.flatnonzero(unit_of_geom == u)]) for u in range(n_units)]

    # --- 2. Grid ------------------------------------------------------------------------------
    tiling = grid_tiling(options.tiling)
    assert tiling is not None  # noqa: S101 (other tilings are unsupported options)
    m, k = choose_grid(data, options.tile_scale, n, tiling)
    grid = build_grid(m, k, options.rotation, tiling)
    lattice = grid.lattice()
    step = grid.step
    n_tiles = len(grid.centers)
    if show_progress:
        print(f"[tiles] sphere grid ({m}, {k}): {n_tiles} tiles for {n} needed")

    # --- 3. Pieces and land masses ---------------------------------------------------------------
    # With one tile per region the pieces are the regions. Otherwise the parts of a unit that lie near its main
    # part form one piece; remote parts get tiles of their own (``_split_into_pieces``).
    plain = data.group_ids_G is None and bool(np.all(counts == 1))
    unit_order = _canonical_order(unit_geom, _EARTH_BOUNDS)
    geom_rank = np.empty(n_geoms, dtype=np.intp)
    geom_rank[_canonical_order(regions, _EARTH_BOUNDS)] = np.arange(n_geoms)
    if plain:
        piece_geom = regions
        capacity: NDArray[np.intp] = np.ones(n_geoms, dtype=np.intp)
        piece_unit_arr: NDArray[np.intp] = np.arange(n_geoms, dtype=np.intp)
    else:
        piece_geom, piece_cap, piece_unit = _split_into_pieces(
            unit_geom, unit_cap, unit_order, step, _close_parts(step), SphereShape.union
        )
        capacity = np.array(piece_cap, dtype=np.intp)
        piece_unit_arr = np.array(piece_unit, dtype=np.intp)
    n_pieces = len(piece_geom)
    working, morphed = (
        morph_pieces(piece_geom, capacity, options.morph_options, show_progress, sphere=True)
        if options.pre_morph
        else (piece_geom, False)
    )
    piece_part = land_masses(piece_geom)
    need = np.bincount(piece_part, weights=capacity, minlength=int(piece_part.max()) + 1).astype(np.intp)
    order = np.argsort(-need, kind="stable")  # the land mass that needs most tiles first
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    piece_part, need = rank[piece_part], need[order]
    outlines = [SphereShape.union([working[i] for i in np.flatnonzero(piece_part == j)]) for j in range(len(need))]

    # --- 4. Choose the tiles --------------------------------------------------------------------
    if show_progress:
        print(f"[tiles] assigning {n} tile(s) to {n_geoms} region(s)")
    default_compactness = 0.0 if plain else 0.75
    compactness = default_compactness if options.compactness is None else options.compactness

    def allocate() -> Allocation:
        return allocate_tiles(
            outlines,
            need,
            grid.centers,
            _neighbors_matrix(grid),
            allocation_size(n, n_tiles, compactness),
            options.components,
            _tile_order(outlines, grid, step),
            positions=_centers_of(outlines),
            sphere=True,
        )

    cost: NDArray[np.float64] | None
    if plain:
        # By default every tile is a candidate; a compactness above 0 or a components other than "separate" asks for
        # the allocation, which limits each region to the tiles of its land mass.
        problem = _SphereProblem(regions, piece_part, grid, links, vectors, working)
        allowed: NDArray[np.intp] = np.arange(n_tiles, dtype=np.intp)
        usable = None
        if compactness > 0 or options.components != "separate":
            allocation = allocate()
            allowed = allocation.tiles
            usable = np.zeros((n_geoms, n_tiles), dtype=bool)
            usable[:, allowed] = allocation.part_of_tile[allowed][None, :] == piece_part[:, None]
        tile_of = solve_problem(problem, usable)
        label: NDArray[np.intp] = np.full(n_tiles, RESERVE, dtype=np.intp)
        label[tile_of] = np.arange(n_geoms)
        land_share = problem.land_share
        cost = None
    else:
        allocation = allocate()
        allowed = allocation.tiles
        _warn_dense(n_pieces, len(allowed), n_tiles)
        cost = np.full((n_pieces, n_tiles), FORBIDDEN)
        foreign = allocation.part_of_tile[allowed][None, :] != piece_part[:, None]
        cost[:, allowed] = _piece_cost(working, _centers_of(working), grid.centers[allowed], step) + foreign * FORBIDDEN
        label = assign_groups(cost, capacity, allowed, lattice, step)
        land_share = np.minimum(land_cover(grid, piece_geom, piece_part).sum(axis=0), 1.0)
    warn_defects(label, cost, n_pieces, lattice.nbrs, stacklevel=4)

    # --- 5. Tiles of each unit go to its regions --------------------------------------------------
    assignment = hand_to_members(label, piece_unit_arr, unit_of_geom, geom_rank, _fit_members(grid, vectors, counts))
    if links is not None and data.group_ids_G is not None:
        arrange_in_groups(assignment, geom_rank, unit_of_geom, links, vectors, lattice, step)

    # --- 6. Result --------------------------------------------------------------------------------
    if show_progress:
        print("[tiles] building the result")
    taken = np.flatnonzero(assignment >= 0)
    output_tiles = taken[np.argsort(assignment[taken], kind="stable")]  # by region, then by tile
    region_of = assignment[output_tiles]
    shapes, outlines_ll = draw_tiles(grid.centers[output_tiles], [grid.corners[t] for t in output_tiles.tolist()])
    radius = np.array([symbol.radius for symbol in shapes])
    base_size = float(radius.mean())
    # A symbol of a region draws at its radius as a share of the radius of a tile with the mean area of a needed tile,
    # as on the plane: at "max" the largest symbol fills its tile.
    coverage_radius = math.sqrt(
        math.fsum(g.area for g in (unit_geom if data.group_ids_G is not None else regions)) / n / math.pi
    )
    symbol_sizes = np.zeros(n_geoms)
    symbol_sizes[data.source_indices if data.source_indices is not None else slice(None)] = data.sizes
    spread = _tile_shares(symbol_sizes, coverage_radius, options.spacing)
    positions, data, _ = _sphere.to_result_coordinates(grid.centers[output_tiles], data, None)
    transforms = [
        Transform(position=(float(x), float(y)), scale=float(spread[g] * radius[i] / base_size))
        for i, ((x, y), g) in enumerate(zip(positions, region_of.tolist(), strict=True))
    ]

    tiles_gdf, regions_gdf = tile_tables(outlines_ll, region_of, counts, data.group_ids_G, data.source_gdf.index)
    per_region = np.bincount(region_of, minlength=n_geoms)
    regions_correct = int(np.sum(per_region == counts))
    n_split, n_stray = split_groups(label, n_pieces, lattice.nbrs)
    n_pockets, n_holes, n_land_holes = _occupancy(label >= 0, lattice.nbrs, land_share)
    metrics = AlgorithmMetrics(
        converged=regions_correct == n_geoms and n_split == 0,
        iterations=1,
        final_overlaps=0,
        algorithm=TileMetrics(
            tiling=tiling,
            tile_size=float(step * RADIUS),
            n_tiles=n_tiles,
            n_allowed=len(allowed),
            n_parts=len(need),
            pre_morphed=morphed,
            regions_correct=regions_correct,
            regions_total=n_geoms,
            n_split_groups=n_split,
            n_stray_tiles=n_stray,
            n_pockets=n_pockets,
            n_holes=n_holes,
            n_land_holes=n_land_holes,
        ),
    )
    source_indices = region_of.astype(np.intp)
    group_ids = None
    if data.group_ids_G is not None:
        group_ids = data.group_ids_G[source_indices]
    elif data.source_indices is not None:
        group_ids = source_indices.copy()
    return TileLayoutResult(
        canonical_symbol=resolve_tiling(tiling).canonical_symbol(),
        transforms=transforms,
        base_size=base_size,
        positions=np.asarray(data.geometry_positions),
        sizes=data.sizes,
        adjacency=data.adjacency,
        bounds=data.bounds,
        crs=data.source_gdf.crs.to_wkt() if data.source_gdf.crs is not None else None,
        metrics=metrics,
        tiling_result=None,
        assignments=np.asarray(output_tiles, dtype=np.intp),
        tiles_gdf=tiles_gdf,
        regions_gdf=regions_gdf,
        counts=counts,
        allowed_tile_indices=allowed,
        tile_symbols=list(shapes),
        _grid=(m, k, float(options.rotation), tiling),
        _size_column=data._size_column,
        _sizing=None
        if data._sizing is None
        else dataclasses.replace(data._sizing, coverage_radius=coverage_radius, spacing=options.spacing),
        _group_values=data._group_values,
        valid_mask=data.valid_mask,
        source_indices=source_indices,
        group_ids=group_ids,
        projection="sphere",
    )
