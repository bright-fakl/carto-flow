"""The tile layout on the sphere (``projection="sphere"``): tiles of a hexagon grid of the sphere.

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

The layout data is prepared in the cylindrical equal-area plane of the earth (``data.source_gdf``); the tiles are
placed with unit vectors and drawn as in :mod:`..._sphere`: every tile is a polygon in the equal-area projection
centered on it, and the result is converted to longitude and latitude.
"""

from __future__ import annotations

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

from ....geo_utils.plane import RADIUS, plane_to_lonlat
from ....geo_utils.sphere import DEFAULT_DENSIFY, _convert, _unit_vectors
from ...adjacency import find_neighbor_pairs
from ..layout_result import AlgorithmMetrics, Transform
from ._allocation import Allocation, allocate_tiles, allocation_size
from ._assignment import (
    FORBIDDEN,
    RESERVE,
    assign_groups,
    hand_to_members,
    match_members,
    split_groups,
    warn_defects,
)
from ._links import arrange_in_groups, link_strengths
from ._premorph import morph_pieces
from ._single import _COAST_SAMPLES, _group_islands, _Problem, solve_problem
from ._sphere_grid import SphereGrid, build_grid, grid_indices

if TYPE_CHECKING:
    from ..data_prep import LayoutData
    from ..layout_result import TileLayoutResult

_WGS84 = pyproj.CRS.from_epsg(4326)
_MAX_TILES = 6000  # most tiles of the grid; the solver holds a matrix of the touching tiles
_EDGE_ARC = 0.02  # longest arc, in radians, between two points of the outline of a tile
_MERGE_PRECISION = 1e-3  # grid in degrees (about 100 m) on which the tiles of a region are joined: shared edges meet
_COAST_SPACING = 0.02  # spacing of the outline points that the coast samples are compared with, in tile steps
_COAST_ALONGSIDE = 0.05  # arc in tile steps within which another region runs alongside (as in the plane)
_BOUNDARY_ARC = 0.1  # spacing of the points of a region outline, as a share of the distance between tiles


def unsupported_options(options: Any) -> list[str]:
    """Names of the options and arguments of the tile layout that it does not support on the sphere."""
    from ...tiling import resolve_tiling

    given = [
        ("offset", tuple(float(v) for v in options.offset) != (0.0, 0.0)),
        ("a tiling other than 'hexagon'", type(resolve_tiling(options.tiling)) is not type(resolve_tiling("hexagon"))),
    ]
    return [name for name, used in given if used]


def choose_grid(data: LayoutData, tile_scale: float, n: int) -> tuple[int, int]:
    """Indices of the grid: the smallest with at least as many tiles as the earth holds of ``tile_scale`` tile areas.

    A tile has ``tile_scale`` times the mean area of a needed tile (the area of the input divided by the *n* tiles
    needed); the grid has at least that many tiles to cover the sphere, and at least *n*.
    """
    area = math.fsum(shapely.area(np.asarray(data.source_gdf.geometry.values, dtype=object)))
    if not area > 0:
        raise ValueError("the regions have no area")
    wanted = max(n, math.ceil(4.0 * math.pi * RADIUS**2 * n / (tile_scale * area)))
    if wanted > _MAX_TILES:
        raise ValueError(
            f"projection='sphere': the grid covers the whole earth and its tile size follows the mean area of the "
            f"regions, so regions that cover only a small part of the earth need {wanted} tiles, and at most "
            f"{_MAX_TILES} are supported. For regions in one part of the earth, use projection='auto' (it picks "
            "a local equal-area projection, with shapes within a few percent of the sphere for data within about "
            "30 degrees of its center). Or pass a larger tile_scale: fewer, larger tiles, with more space between "
            "regions. A cartogram result computed on the sphere is continued there with 'auto': pass its "
            "to_geodataframe() instead."
        )
    return grid_indices(wanted)


# ---------------------------------------------------------------------------
# The problem of the solver
# ---------------------------------------------------------------------------


def _unit(lonlat: NDArray) -> NDArray:
    return _unit_vectors(lonlat[:, 0], lonlat[:, 1])


def _boundary_points(regions: Sequence, spacing: float) -> tuple[NDArray, NDArray]:
    """Points of the outlines of *regions* as unit vectors, at most *spacing* apart, and the region of each."""
    parts, of_part = shapely.get_parts(np.asarray(regions, dtype=object), return_index=True)
    rings, part = shapely.get_rings(parts, return_index=True)  # a MultiPolygon itself has no rings
    region = of_part[part]
    xy, ring = shapely.get_coordinates(rings, return_index=True)
    vectors = _unit(plane_to_lonlat(xy))
    chord = np.linalg.norm(vectors[1:] - vectors[:-1], axis=1)
    pieces = np.where(ring[1:] == ring[:-1], np.ceil(chord / spacing), 1).astype(np.intp)
    cut = np.flatnonzero(pieces > 1)
    count = pieces[cut] - 1
    segment = np.repeat(cut, count)
    along = (np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count) + 1) / np.repeat(pieces[cut], count)
    extra = vectors[segment] * (1.0 - along)[:, None] + vectors[segment + 1] * along[:, None]
    extra /= np.maximum(np.linalg.norm(extra, axis=1, keepdims=True), 1e-12)
    owner = region[ring]
    return np.vstack([vectors, extra]), np.concatenate([owner, owner[segment]])


def _outline_samples(geometry: shapely.Geometry, fractions: NDArray) -> NDArray | None:
    """Unit vectors of the points at *fractions* of the arc length of the outline of *geometry*, or None without one."""
    rings = [r for r in shapely.get_rings(shapely.get_parts(geometry)) if len(shapely.get_coordinates(r)) > 1]
    if not rings:
        return None
    xy, ring = shapely.get_coordinates(np.asarray(rings, dtype=object), return_index=True)
    vectors = _unit(plane_to_lonlat(xy))
    arc = np.linalg.norm(vectors[1:] - vectors[:-1], axis=1)
    arc[ring[1:] != ring[:-1]] = 0.0  # no outline between the end of a ring and the start of the next
    along = np.r_[0.0, np.cumsum(arc)]
    if along[-1] <= 0:
        return None
    at = fractions * along[-1]
    i = np.clip(np.searchsorted(along, at, side="right") - 1, 0, len(arc) - 1)
    t = (at - along[i]) / np.where(arc[i] > 0, arc[i], 1.0)
    samples = vectors[i] * (1.0 - t)[:, None] + vectors[i + 1] * t[:, None]
    return samples / np.maximum(np.linalg.norm(samples, axis=1, keepdims=True), 1e-12)


def land_masses(regions: NDArray) -> NDArray[np.intp]:
    """Land mass of each region of the plane: regions that touch, also across longitude 180, share one.

    The masses are numbered by their number of regions, largest first, then by area.
    """
    from .._sphere import seam_shifted

    n = len(regions)
    graph = np.zeros((n, n), dtype=bool)
    for shapes in (regions, seam_shifted(regions)):
        i, j = shapely.STRtree(shapes).query(shapes, predicate="intersects")
        graph[i, j] = True
    labels = connected_components(csr_array(graph), directed=False)[1]
    size = np.bincount(labels)
    area = np.bincount(labels, weights=shapely.area(regions))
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

    *geometries* are the regions in the cylindrical equal-area plane and *vectors* their positions on the sphere;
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
        """Neighbors, also across longitude 180: a pair keeps the longer of its borders in the two maps."""
        from .._sphere import seam_shifted

        found: dict[tuple[int, int], float] = {}
        for shapes in (geometries, list(seam_shifted(np.asarray(geometries, dtype=object)))):
            for a, b, w in find_neighbor_pairs(shapes):
                found[(a, b)] = max(w, found.get((a, b), 0.0))
        return [(a, b, w) for (a, b), w in sorted(found.items())]

    def _nearby(self, geometries: list, distance: float) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
        """Pairs of regions with outlines less than *distance* radians apart, measured over the sphere."""
        points, owner = _boundary_points(geometries, _BOUNDARY_ARC * self.step)
        reach = np.nextafter(2.0 * math.sin(distance / 2.0), np.inf)
        self._near[:] = False
        # one region at a time: a list of all close pairs of points takes much memory
        for r in range(len(geometries) - 1):
            mine, later = points[owner == r], owner > r
            if len(mine) and later.any():
                found, _ = cKDTree(mine).query(points[later], distance_upper_bound=reach)
                self._near[r, owner[later][np.isfinite(found)]] = True
        self._near |= self._near.T
        i, j = np.nonzero(self._near)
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
        points, owner = _boundary_points(geometries, _COAST_SPACING * step)
        tree = cKDTree(points)
        reach = 2.0 * math.sin(_COAST_ALONGSIDE * step / 2.0)
        fractions = (np.arange(_COAST_SAMPLES) + 0.5) / _COAST_SAMPLES
        share, direction = np.zeros(n), np.zeros((n, 3))
        for r, geometry in enumerate(geometries):
            samples = _outline_samples(geometry, fractions)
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


def _inside(land: shapely.Geometry, xy: NDArray) -> NDArray[np.bool_]:
    """Whether each point of the cylindrical equal-area plane lies in *land*, which may continue past longitude 180."""
    width = 2.0 * math.pi * RADIUS
    x0, y0, x1, y1 = land.bounds
    shapely.prepare(land)
    inside = np.zeros(len(xy), dtype=bool)
    # the land may continue beyond longitude 180 in the plane: test the points one turn to either side too
    for turn in (-width, 0.0, width):
        x = xy[:, 0] + turn
        near = np.flatnonzero((x >= x0) & (x <= x1) & (xy[:, 1] >= y0) & (xy[:, 1] <= y1))
        inside[near] |= shapely.contains_xy(land, x[near], xy[near, 1])
    return inside


def land_cover(grid: SphereGrid, working: list, part: NDArray[np.intp]) -> NDArray[np.float64]:
    """Share of each tile of *grid* over each land mass, shape ``(land masses, tiles)``.

    *working* are the shapes in the plane and *part* the land mass of each.
    """
    sample, tile = _fan_samples(grid)
    xy = _plane_coordinates(sample)
    cover = np.zeros((int(part.max()) + 1, len(grid.centers)))
    for j in range(cover.shape[0]):
        land = shapely.union_all([working[i] for i in np.flatnonzero(part == j)])
        inside = _inside(land, xy)
        cover[j] = np.bincount(tile, weights=inside, minlength=len(cover[j])) / np.bincount(
            tile, minlength=len(cover[j])
        )
    return cover


def _plane_coordinates(vectors: NDArray) -> NDArray:
    """Coordinates in the cylindrical equal-area plane of unit vectors."""
    from ....geo_utils.plane import lonlat_to_plane

    lon = np.degrees(np.arctan2(vectors[:, 1], vectors[:, 0]))
    lat = np.degrees(np.arctan2(vectors[:, 2], np.hypot(vectors[:, 0], vectors[:, 1])))
    return lonlat_to_plane(np.column_stack([lon, lat]))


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


def _tile_lonlat(lon: float, lat: float, local: shapely.Polygon) -> Any:
    """The tile in longitude and latitude, split at longitude 180, with a tile around a pole closed along it."""
    projection = _laea(lon, lat)

    def unproject(xy: NDArray) -> NDArray:
        x, y = np.resize(xy, (max(len(xy), 2), 2)).T
        return np.column_stack(projection(x, y, inverse=True))[: len(xy)]

    return _convert(shapely.segmentize(local, DEFAULT_DENSIFY), unproject, split=True)


def _result_grid(result: TileLayoutResult) -> Any:
    """The grid of *result*.

    The indices of the grid follow from the number of tiles, and the rotation about the polar axis from the position
    of one used tile.
    """
    algorithm = None if result.metrics is None else result.metrics.algorithm
    if algorithm is None or result.assignments is None:
        raise ValueError("Tiling data not available (the result holds no tile count or assignment).")
    m, k = grid_indices(algorithm.n_tiles)
    grid = build_grid(m, k)
    # the used tile farthest from the poles, and its longitude in the grid and in the result
    used = np.asarray(result.assignments)
    i = int(np.argmin(np.abs(grid.centers[used, 2])))
    placed = math.degrees(result.transforms[i].position[0] / RADIUS)  # the positions are in the plane
    return build_grid(m, k, placed - float(_lonlat(grid.centers[used[i : i + 1]])[0, 0]))


def grid_outlines(result: TileLayoutResult) -> list:
    """The outline of every tile of the grid of *result* as one ring in longitude and latitude, not split anywhere."""
    return [_lonlat(_outline(corners)) for corners in _result_grid(result).corners]


def grid_tiles(result: TileLayoutResult) -> list:
    """Every tile of the grid of *result*, used or not, in longitude and latitude, in the order of the grid."""
    grid = _result_grid(result)
    return [
        _tile_lonlat(lon, lat, _local_tile(lon, lat, corners))
        for (lon, lat), corners in zip(_lonlat(grid.centers), grid.corners, strict=True)
    ]


# ---------------------------------------------------------------------------
# Tiles for the parts of regions and groups: what depends on the surface
# ---------------------------------------------------------------------------


def _azimuthal(center: NDArray, vectors: NDArray) -> NDArray:
    """Coordinates of unit *vectors* in the Lambert azimuthal equal-area projection centered on the unit vector *center*."""
    east = np.cross([0.0, 0.0, 1.0], center)
    east = east / norm if (norm := np.linalg.norm(east)) > 1e-9 else np.array([1.0, 0.0, 0.0])
    north = np.cross(center, east)
    k = np.sqrt(2.0 / np.maximum(1.0 + np.clip(vectors @ center, -1.0, 1.0), 1e-9))
    return np.column_stack([k * (vectors @ east), k * (vectors @ north)])


def _centers_of(shapes: Sequence) -> NDArray:
    """Middle of each shape of the plane, as a unit vector."""
    from .._sphere import _region_centers

    lonlat = _region_centers(np.asarray(shapes, dtype=object))
    return _unit(lonlat)


def _angles(a: NDArray, b: NDArray) -> NDArray:
    """Great-circle angles between the unit vectors of *a* (k, 3) and one unit vector *b*."""
    return np.arccos(np.clip(a @ b, -1.0, 1.0))


def _close_parts(step: float) -> Any:
    """The test of ``_split_into_pieces`` for parts within *step* radians of the main part of a unit."""

    def close(main: shapely.Geometry, parts: list) -> list[bool]:
        points, owner = _boundary_points([main, *parts], _BOUNDARY_ARC * step)
        tree = cKDTree(points[owner == 0])
        reach = 2.0 * math.sin(step / 2.0)
        found = [False] * len(parts)
        for k in range(len(parts)):
            near, _ = tree.query(points[owner == k + 1], distance_upper_bound=reach)
            found[k] = bool(np.isfinite(near).any())
        return found

    return close


def _piece_cost(pieces: list, positions: NDArray, tiles: NDArray, step: float, weight: float = 0.1) -> NDArray:
    """Cost of giving each of the *tiles* (unit vectors) to each piece, as ``group_cost`` on the plane.

    The squared distance in steps from the tile center to the piece (0 inside it), plus *weight* times the squared
    distance to its position. Distances are great-circle angles.
    """
    xy = _plane_coordinates(tiles)
    cost = np.zeros((len(pieces), len(tiles)))
    for i, piece in enumerate(pieces):
        outside = ~_inside(piece, xy)
        distance = np.zeros(len(tiles))
        if outside.any():
            points, _ = _boundary_points([piece], _BOUNDARY_ARC * step)
            chord, _ = cKDTree(points).query(tiles[outside])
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
    xy = _plane_coordinates(grid.centers)

    def rank(part: int, free: NDArray[np.intp], single: bool, anchor: NDArray) -> NDArray[np.intp]:
        points, _ = _boundary_points([outlines[part]], _BOUNDARY_ARC * step)
        if np.array_equal(anchor, centers[part]):
            tiles, plane = grid.centers[free], xy[free]
        else:  # the tiles as seen from the land mass: carried back by the rotation that took it to the anchor
            tiles = grid.centers[free] @ _turn(centers[part], anchor)
            plane = _plane_coordinates(tiles)
        chord, _ = cKDTree(points).query(tiles)
        distance = 2.0 * np.arcsin(np.clip(chord / 2.0, 0.0, 1.0))
        inside = _inside(outlines[part], plane)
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
            members, counts, _azimuthal(middle, vectors[members]), _azimuthal(middle, grid.centers[tiles])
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
    """The tile layout of *data* on the sphere: tiles of the hexagon grid for the regions or groups, as a result."""
    from ...symbols import HexagonSymbol, _CenteredTileSymbol
    from .. import _sphere
    from ..layout_result import TileLayoutResult
    from . import TileMetrics, _canonical_order, _split_into_pieces, _warn_dense

    unsupported = unsupported_options(options)
    if unsupported:
        raise ValueError(
            f"projection='sphere': the tile layout on the sphere does not support {', '.join(unsupported)}"
        )

    # --- 1. Input -----------------------------------------------------------------------------
    regions = list(shapely.make_valid(np.asarray(data.source_gdf.geometry.values, dtype=object)))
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
    unit_geom = [shapely.union_all([regions[i] for i in np.flatnonzero(unit_of_geom == u)]) for u in range(n_units)]

    # --- 2. Grid ------------------------------------------------------------------------------
    m, k = choose_grid(data, options.tile_scale, n)
    grid = build_grid(m, k, options.rotation)
    lattice = grid.lattice()
    step = grid.step
    n_tiles = len(grid.centers)
    if show_progress:
        print(f"[tiles] sphere grid ({m}, {k}): {n_tiles} tiles for {n} needed")

    # --- 3. Pieces and land masses ---------------------------------------------------------------
    # With one tile per region the pieces are the regions. Otherwise the parts of a unit that lie near its main
    # part form one piece; remote parts get tiles of their own (``_split_into_pieces``).
    plain = data.group_ids_G is None and bool(np.all(counts == 1))
    unit_order = _canonical_order(unit_geom, data.bounds)
    geom_rank = np.empty(n_geoms, dtype=np.intp)
    geom_rank[_canonical_order(regions, data.bounds)] = np.arange(n_geoms)
    if plain:
        piece_geom = regions
        capacity: NDArray[np.intp] = np.ones(n_geoms, dtype=np.intp)
        piece_unit_arr: NDArray[np.intp] = np.arange(n_geoms, dtype=np.intp)
    else:
        piece_geom, piece_cap, piece_unit = _split_into_pieces(
            unit_geom, unit_cap, unit_order, step, _close_parts(step)
        )
        capacity = np.array(piece_cap, dtype=np.intp)
        piece_unit_arr = np.array(piece_unit, dtype=np.intp)
    n_pieces = len(piece_geom)
    working, morphed = (
        morph_pieces(piece_geom, capacity, options.morph_options, show_progress, sphere=True)
        if options.pre_morph
        else (piece_geom, False)
    )
    piece_array = np.asarray(piece_geom, dtype=object)
    piece_part = land_masses(piece_array)
    need = np.bincount(piece_part, weights=capacity, minlength=int(piece_part.max()) + 1).astype(np.intp)
    order = np.argsort(-need, kind="stable")  # the land mass that needs most tiles first
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    piece_part, need = rank[piece_part], need[order]
    working_array = np.asarray(working, dtype=object)
    outlines = [shapely.union_all(working_array[piece_part == j]).buffer(0) for j in range(len(need))]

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
    centers = _lonlat(grid.centers[output_tiles])
    local = [
        _local_tile(lon, lat, grid.corners[t]) for (lon, lat), t in zip(centers, output_tiles.tolist(), strict=True)
    ]
    shapes = [_CenteredTileSymbol(polygon, (0.0, 0.0)) for polygon in local]
    radius = np.array([s.radius for s in shapes])
    base_size = float(radius.mean())
    # A symbol of a region draws at its radius as a share of the radius of a tile with the mean area of a needed tile,
    # as on the plane: at "max" the largest symbol fills its tile.
    coverage_radius = math.sqrt(
        math.fsum(shapely.area(np.asarray(unit_geom if data.group_ids_G is not None else regions, dtype=object)))
        / n
        / math.pi
    )
    symbol_sizes = np.zeros(n_geoms)
    symbol_sizes[data.source_indices if data.source_indices is not None else slice(None)] = data.sizes
    spread = symbol_sizes / coverage_radius if float(np.max(data.sizes)) > 0 else np.ones(n_geoms)
    spread = spread / (1.0 + options.spacing)
    positions, data, _ = _sphere.to_result_coordinates(grid.centers[output_tiles], data, None)
    transforms = [
        Transform(position=(float(x), float(y)), scale=float(spread[g] * radius[i] / base_size))
        for i, ((x, y), g) in enumerate(zip(positions, region_of.tolist(), strict=True))
    ]

    outlines_ll = [_tile_lonlat(lon, lat, polygon) for (lon, lat), polygon in zip(centers, local, strict=True)]
    tiles_gdf = gpd.GeoDataFrame({"geometry_id": region_of.tolist()}, geometry=outlines_ll, crs=_WGS84)
    if data.group_ids_G is not None:
        groups = np.unique(data.group_ids_G)
        members = [np.flatnonzero(data.group_ids_G == g) for g in groups]
        regions_gdf = gpd.GeoDataFrame(
            {
                "tile_count": [int(np.isin(region_of, m_).sum()) for m_ in members],
                "target_count": [len(m_) for m_ in members],
                "group_id": groups.tolist(),
            },
            geometry=[
                _merged([o for o, g in zip(outlines_ll, region_of.tolist(), strict=True) if g in set(m_.tolist())])
                for m_ in members
            ],
            crs=_WGS84,
        )
    else:
        by_region = [
            [o for o, g in zip(outlines_ll, region_of.tolist(), strict=True) if g == i] for i in range(n_geoms)
        ]
        regions_gdf = gpd.GeoDataFrame(
            {"tile_count": [len(x) for x in by_region], "target_count": counts.tolist()},
            geometry=[_merged(x) if x else None for x in by_region],
            index=data.source_gdf.index,
            crs=_WGS84,
        )
    per_region = np.bincount(region_of, minlength=n_geoms)
    regions_correct = int(np.sum(per_region == counts))
    n_split, n_stray = split_groups(label, n_pieces, lattice.nbrs)
    n_pockets, n_holes, n_land_holes = _occupancy(label >= 0, lattice.nbrs, land_share)
    metrics = AlgorithmMetrics(
        converged=regions_correct == n_geoms and n_split == 0,
        iterations=1,
        final_overlaps=0,
        algorithm=TileMetrics(
            tiling="hexagon",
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
        canonical_symbol=HexagonSymbol(),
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
        _size_column=data._size_column,
        _group_values=data._group_values,
        valid_mask=data.valid_mask,
        source_indices=source_indices,
        group_ids=group_ids,
        projection="sphere",
    )
