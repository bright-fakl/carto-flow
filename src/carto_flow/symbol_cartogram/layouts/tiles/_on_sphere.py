"""The tile layout on the sphere (``projection="sphere"``): one tile per region on a hexagon grid of the sphere.

The tile solver (``_single.py``, ``_anneal.py``) works on a lattice description and needs nothing else of the surface
the tiles lie on. This module supplies the lattice (:mod:`._sphere_grid`) and the input of the solver for regions on
the sphere: positions as unit vectors, neighbors that include the regions across longitude 180, great-circle
distances between regions, and the land under a tile from sample points. The coast term and the straight-line push of
the annealing are off on the sphere.

The layout data is prepared in the cylindrical equal-area plane of the earth (``data.source_gdf``); the tiles are
placed with unit vectors and drawn as in :mod:`..._sphere`: every tile is a polygon in the equal-area projection
centered on it, and the result is converted to longitude and latitude.
"""

from __future__ import annotations

import math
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
from ._single import _group_islands, _Problem, solve_problem
from ._sphere_grid import SphereGrid, build_grid, grid_indices

if TYPE_CHECKING:
    from ..data_prep import LayoutData
    from ..layout_result import TileLayoutResult

_WGS84 = pyproj.CRS.from_epsg(4326)
_MAX_TILES = 6000  # most tiles of the grid; the solver holds a matrix of the touching tiles
_EDGE_ARC = 0.02  # longest arc, in radians, between two points of the outline of a tile
_BOUNDARY_ARC = 0.1  # spacing of the points of a region outline, as a share of the distance between tiles


def unsupported_options(options: Any, data: LayoutData) -> list[str]:
    """Names of the options and arguments of the tile layout that it does not support on the sphere."""
    from ...tiling import resolve_tiling

    counts = data.counts_G
    given = [
        ("tile_count", counts is not None and bool(np.any(counts != 1))),
        ("group_by", data.group_ids_G is not None),
        ("point input", data.point_input),
        ("compactness", options.compactness is not None),
        ("components other than 'separate'", options.components != "separate"),
        ("pre_morph", options.pre_morph),
        ("offset", tuple(float(v) for v in options.offset) != (0.0, 0.0)),
        ("a tiling other than 'hexagon'", type(resolve_tiling(options.tiling)) is not type(resolve_tiling("hexagon"))),
    ]
    return [name for name, used in given if used]


def choose_grid(data: LayoutData, tile_scale: float) -> tuple[int, int]:
    """Indices of the grid: the smallest with at least as many tiles as the earth holds of ``tile_scale`` tile areas.

    A tile has ``tile_scale`` times the mean area of a region (the area of the input divided by the number of regions);
    the grid has at least that many tiles to cover the sphere, and at least one per region.
    """
    n = len(data.source_gdf)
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
            "regions."
        )
    return grid_indices(wanted)


# ---------------------------------------------------------------------------
# The problem of the solver
# ---------------------------------------------------------------------------


def _unit(lonlat: NDArray) -> NDArray:
    return _unit_vectors(lonlat[:, 0], lonlat[:, 1])


def _boundary_points(regions: Sequence, spacing: float) -> tuple[NDArray, NDArray]:
    """Points of the outlines of *regions* as unit vectors, at most *spacing* apart, and the region of each."""
    rings, region = shapely.get_rings(np.asarray(regions, dtype=object), return_index=True)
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

    *geometries* and *working* are the regions in the cylindrical equal-area plane, *vectors* their positions on the
    sphere, and *grid* the tiles. Distances between regions are great-circle distances in radians, as the step is.
    """

    def __init__(
        self,
        geometries: list,
        part: NDArray[np.intp],
        grid: SphereGrid,
        links: NDArray[np.float64] | None,
        vectors: NDArray[np.float64],
    ) -> None:
        self._vectors = vectors
        self._grid = grid
        self._near: NDArray[np.bool_] = np.zeros((len(geometries),) * 2, dtype=bool)
        super().__init__(geometries, geometries, part, grid.lattice(), [], grid.step, links)

    def _positions(self, geometries: list) -> NDArray[np.float64]:
        return self._vectors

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
        pairs = cKDTree(points).query_pairs(2.0 * math.sin(distance / 2.0), output_type="ndarray")
        a, b = owner[pairs[:, 0]], owner[pairs[:, 1]]
        keep = a != b
        self._near[:] = False
        self._near[a[keep], b[keep]] = self._near[b[keep], a[keep]] = True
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
        return np.zeros(len(geometries)), np.zeros((len(geometries), 3))

    def _cover(self, working: list, part: NDArray[np.intp], polygons: Sequence) -> NDArray[np.float64]:
        """Share of each tile over each land mass: the share of its sample points inside the regions of the mass."""
        sample, tile = _fan_samples(self._grid)
        xy = _plane_coordinates(sample)
        width = 2.0 * math.pi * RADIUS
        cover = np.zeros((int(part.max()) + 1, len(self._grid.centers)))
        for j in range(cover.shape[0]):
            land = shapely.union_all([working[i] for i in np.flatnonzero(part == j)])
            x0, y0, x1, y1 = land.bounds
            shapely.prepare(land)
            inside = np.zeros(len(xy), dtype=bool)
            # a land mass may continue beyond longitude 180 in the plane: test the points one turn to either side too
            for turn in (-width, 0.0, width):
                x = xy[:, 0] + turn
                near = np.flatnonzero((x >= x0) & (x <= x1) & (xy[:, 1] >= y0) & (xy[:, 1] <= y1))
                inside[near] |= shapely.contains_xy(land, x[near], xy[near, 1])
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


# ---------------------------------------------------------------------------
# The layout
# ---------------------------------------------------------------------------


def _occupancy(tile_of: NDArray, problem: _SphereProblem) -> tuple[int, int, int]:
    """Number of pockets, holes and land holes of the used tiles.

    A pocket is an unused tile with more than half of its neighbors used. A hole is an unused tile that is not in the
    largest connected set of unused tiles, so that used tiles enclose it. A land hole has more than half of its area
    over the input.
    """
    nbrs = problem.lattice.nbrs
    m = len(nbrs)
    used = np.zeros(m, dtype=bool)
    used[tile_of] = True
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
    return n_pockets, len(holes), int(np.sum(problem.land_share[holes] > 0.5))


def compute_on_sphere(options: Any, data: LayoutData, show_progress: bool = True) -> TileLayoutResult:
    """The tile layout of *data* on the sphere: one tile per region on the hexagon grid, as a layout result."""
    from ...symbols import HexagonSymbol, _CenteredTileSymbol
    from .. import _sphere
    from ..layout_result import TileLayoutResult
    from . import TileMetrics
    from ._links import link_strengths

    unsupported = unsupported_options(options, data)
    if unsupported:
        raise ValueError(
            f"projection='sphere': the tile layout on the sphere gives one tile per region and does not support "
            f"{', '.join(unsupported)}"
        )
    regions = list(shapely.make_valid(np.asarray(data.source_gdf.geometry.values, dtype=object)))
    n = len(regions)
    vectors = np.asarray(data.geometry_positions, dtype=float)

    # --- Grid ---------------------------------------------------------------------------------
    m, k = choose_grid(data, options.tile_scale)
    grid = build_grid(m, k, options.rotation)
    if show_progress:
        print(f"[tiles] sphere grid ({m}, {k}): {len(grid.centers)} tiles for {n} regions")

    # --- Assignment -----------------------------------------------------------------------------
    links = link_strengths(data.adjacency, n) if data.user_adjacency else None
    part = land_masses(np.asarray(regions, dtype=object))
    if show_progress:
        print(f"[tiles] assigning {n} tile(s) to {n} region(s)")
    problem = _SphereProblem(regions, part, grid, links, vectors)
    tile_of = solve_problem(problem)

    # --- Result ---------------------------------------------------------------------------------
    if show_progress:
        print("[tiles] building the result")
    centers = _lonlat(grid.centers[tile_of])
    local = [_local_tile(lon, lat, grid.corners[t]) for (lon, lat), t in zip(centers, tile_of.tolist(), strict=True)]
    shapes = [_CenteredTileSymbol(polygon, (0.0, 0.0)) for polygon in local]
    radius = np.array([s.radius for s in shapes])
    base_size = float(radius.mean())
    # A symbol of a region draws at its radius as a share of the radius of a tile with the mean area of a region,
    # as on the plane: at "max" the largest symbol fills its tile.
    coverage_radius = math.sqrt(math.fsum(shapely.area(np.asarray(regions, dtype=object))) / n / math.pi)
    sizes = np.asarray(data.sizes, dtype=float)
    spread = sizes / coverage_radius if float(np.max(sizes)) > 0 else np.ones(n)
    spread = spread / (1.0 + options.spacing)
    positions, data, _ = _sphere.to_result_coordinates(grid.centers[tile_of], data, None)
    transforms = [
        Transform(position=(float(x), float(y)), scale=float(spread[i] * radius[i] / base_size))
        for i, (x, y) in enumerate(positions)
    ]

    outlines = [_tile_lonlat(lon, lat, polygon) for (lon, lat), polygon in zip(centers, local, strict=True)]
    tiles_gdf = gpd.GeoDataFrame({"geometry_id": np.arange(n).tolist()}, geometry=outlines, crs=_WGS84)
    regions_gdf = gpd.GeoDataFrame(
        {"tile_count": np.ones(n, dtype=int).tolist(), "target_count": np.ones(n, dtype=int).tolist()},
        geometry=list(outlines),
        index=data.source_gdf.index,
        crs=_WGS84,
    )
    n_pockets, n_holes, n_land_holes = _occupancy(tile_of, problem)
    metrics = AlgorithmMetrics(
        converged=True,
        iterations=1,
        final_overlaps=0,
        algorithm=TileMetrics(
            tiling="hexagon",
            tile_size=float(grid.step * RADIUS),
            n_tiles=len(grid.centers),
            n_allowed=len(grid.centers),
            n_parts=int(part.max()) + 1,
            regions_correct=n,
            regions_total=n,
            n_pockets=n_pockets,
            n_holes=n_holes,
            n_land_holes=n_land_holes,
        ),
    )
    source_indices = np.arange(n, dtype=np.intp)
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
        assignments=np.asarray(tile_of, dtype=np.intp),
        tiles_gdf=tiles_gdf,
        regions_gdf=regions_gdf,
        counts=np.ones(n, dtype=np.intp),
        allowed_tile_indices=np.arange(len(grid.centers), dtype=np.intp),
        tile_symbols=list(shapes),
        valid_mask=data.valid_mask,
        source_indices=source_indices,
        group_ids=source_indices.copy() if data.source_indices is not None else None,
        projection="sphere",
    )
