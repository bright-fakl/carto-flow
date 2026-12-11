"""Tiles on the sphere (``projection="sphere"``): an icosahedral hexagon grid and the assignment of regions to its tiles.

The grid is the dual of a geodesic subdivision of the icosahedron (a Goldberg polyhedron): for the indices ``(m, n)``
it has ``10 * (m * m + m * n + n * n) + 2`` tiles, 12 pentagons and the others hexagons. A tile is the region of the
sphere closer to its center than to any other center (a spherical Voronoi cell), so the tiles cover the sphere
without gaps and overlaps. Lloyd relaxation moves the centers to the centers of their cells, which makes the areas of
the tiles more equal.

The assignment is the one of the planar tile layout (``_single.py``): a linear assignment followed by annealing, with
great-circle distances and with tile and region directions as chords of unit vectors. Each tile is drawn in the
equal-area projection centered on it, as every symbol of a layout on the sphere.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import pyproj
import shapely
from numpy.typing import NDArray
from scipy.spatial import ConvexHull

from ....flow_cartogram.sphere import RADIUS, plane_crs
from ....geo_utils.prescale import components_from_adjacency
from ....geo_utils.sphere import _convert
from ..layout_result import AlgorithmMetrics, Transform

if TYPE_CHECKING:
    from ..data_prep import LayoutData
    from ..layout_result import TileLayoutResult

_WGS84 = pyproj.CRS.from_epsg(4326)
_EDGE_POINTS = 4  # points along each tile edge in a drawn tile
_MAX_TILES = 6000  # most tiles of a grid chosen from the data
_LLOYD_ITERATIONS = 100


# ---------------------------------------------------------------------------
# The grid
# ---------------------------------------------------------------------------


def tile_count(m: int, n: int) -> int:
    """Tiles of the grid with indices *m* and *n*: ``10 * (m * m + m * n + n * n) + 2``."""
    return 10 * (m * m + m * n + n * n) + 2


def grid_indices(minimum: int) -> tuple[int, int]:
    """Indices ``(m, n)``, ``m >= n >= 0``, of the grid with the fewest tiles, at least *minimum*.

    Of the grids with the same number of tiles, the one with ``n = 0`` or ``n = m`` (the mirror-symmetric ones) is
    taken, then the one with the smaller ``n``.
    """
    limit = int(math.sqrt(max(minimum, 12) / 10.0)) + 2
    options = [
        (tile_count(m, n), 0 if n in (0, m) else 1, n, m)
        for m in range(1, limit + 1)
        for n in range(m + 1)
        if tile_count(m, n) >= minimum
    ]
    _, _, n, m = min(options)
    return m, n


def _icosahedron() -> tuple[NDArray, NDArray]:
    """Vertices (two of them at the poles) and counter-clockwise faces of the icosahedron."""
    lat = np.arctan(0.5)
    lon = np.radians(72.0 * np.arange(5))
    north = np.column_stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.full(5, np.sin(lat))])
    south = np.column_stack([
        np.cos(lat) * np.cos(lon + np.pi / 5),
        np.cos(lat) * np.sin(lon + np.pi / 5),
        np.full(5, -np.sin(lat)),
    ])
    vertices = np.vstack([[0.0, 0.0, 1.0], north, south, [0.0, 0.0, -1.0]])
    faces = ConvexHull(vertices).simplices
    for k, (a, b, c) in enumerate(faces):  # outward counter-clockwise
        if np.dot(np.cross(vertices[b] - vertices[a], vertices[c] - vertices[a]), vertices[[a, b, c]].sum(axis=0)) < 0:
            faces[k] = (a, c, b)
    return vertices, faces


def _centers(m: int, n: int) -> NDArray:
    """Unit vectors of the lattice points of the icosahedron with edge vector ``(m, n)``.

    Each face is an equilateral triangle of the triangular lattice with the corners ``0``, ``(m, n)`` and that vector
    turned by 60 degrees. The lattice points inside it, on the face of the icosahedron and then on the sphere, are the
    vertices of the geodesic triangulation; the points on a shared edge or corner are found once.
    """
    e1, e2 = np.array([1.0, 0.0]), np.array([0.5, math.sqrt(3.0) / 2.0])
    v1 = m * e1 + n * e2
    v2 = np.array([[0.5, -math.sqrt(3.0) / 2.0], [math.sqrt(3.0) / 2.0, 0.5]]) @ v1
    basis = np.column_stack([v1, v2])
    span = m + n
    cells = np.array([(i, j) for i in range(-span, span + 1) for j in range(0, 2 * span + 1)], dtype=float)
    points = cells[:, 0:1] * e1 + cells[:, 1:2] * e2
    weights = np.linalg.solve(basis, points.T).T  # barycentric coordinates along v1 and v2
    eps = 1e-9
    inside = (weights[:, 0] >= -eps) & (weights[:, 1] >= -eps) & (weights.sum(axis=1) <= 1 + eps)
    w = weights[inside]
    barycentric = np.column_stack([1.0 - w.sum(axis=1), w[:, 0], w[:, 1]])
    vertices, faces = _icosahedron()
    found = np.vstack([barycentric @ vertices[face] for face in faces])
    found /= np.linalg.norm(found, axis=1, keepdims=True)
    _, first = np.unique(np.round(found, 7), axis=0, return_index=True)
    return found[np.sort(first)]


def _delaunay(centers: NDArray) -> NDArray:
    """Counter-clockwise (seen from outside) triangles of the Delaunay triangulation of points on the sphere."""
    triangles = ConvexHull(centers).simplices
    a, b, c = (centers[triangles[:, k]] for k in range(3))
    flip = np.einsum("ij,ij->i", np.cross(b - a, c - a), a + b + c) < 0
    triangles[flip] = triangles[flip][:, [0, 2, 1]]
    return triangles


def _cells(centers: NDArray) -> tuple[list[NDArray], list[list[int]], NDArray]:
    """Corners (unit vectors, counter-clockwise) and neighbors of the Voronoi cell of every point, and its corners.

    The corners of a cell are the circumcenters of the triangles that meet at its point.
    """
    triangles = _delaunay(centers)
    a, b, c = (centers[triangles[:, k]] for k in range(3))
    corners = np.cross(b - a, c - a)
    corners /= np.linalg.norm(corners, axis=1, keepdims=True)
    around: list[list[int]] = [[] for _ in range(len(centers))]
    for t, tri in enumerate(triangles):
        for p in tri:
            around[p].append(t)
    polygons, neighbors = [], []
    for p, tris in enumerate(around):
        # order the triangles by the angle of their corner around the point
        up = centers[p]
        east = np.cross([0.0, 0.0, 1.0], up)
        if np.linalg.norm(east) < 1e-9:
            east = np.cross([0.0, 1.0, 0.0], up)
        east /= np.linalg.norm(east)
        north = np.cross(up, east)
        angle = np.arctan2(corners[tris] @ north, corners[tris] @ east)
        tris = [tris[k] for k in np.argsort(angle)]
        polygons.append(corners[tris])
        ring = [[q for q in triangles[t] if q != p] for t in tris]  # the two other points of each triangle
        neighbors.append(sorted({int(q) for pair in ring for q in pair}))
    return polygons, neighbors, corners


def _triangle_areas(center: NDArray, polygon: NDArray) -> NDArray:
    """Areas on the unit sphere of the triangles from *center* to each edge of *polygon*."""
    b, c = polygon, np.roll(polygon, -1, axis=0)
    a = np.broadcast_to(center, b.shape)
    numerator = np.abs(np.einsum("ij,ij->i", a, np.cross(b, c)))
    denominator = 1.0 + np.einsum("ij,ij->i", a, b) + np.einsum("ij,ij->i", b, c) + np.einsum("ij,ij->i", c, a)
    return 2.0 * np.arctan2(numerator, denominator)


def cell_areas(centers: NDArray, polygons: list[NDArray]) -> NDArray:
    """Area of each cell on the unit sphere."""
    return np.array([_triangle_areas(c, p).sum() for c, p in zip(centers, polygons, strict=True)])


@dataclass
class SphereGrid:
    """An icosahedral hexagon grid.

    Attributes
    ----------
    m, n : int
        Indices of the grid.
    centers : NDArray
        Unit vectors of the tile centers, shape ``(count, 3)``.
    polygons : list of NDArray
        Corners of each tile as unit vectors, counter-clockwise, ``(k, 3)`` with ``k`` 5 or 6.
    neighbors : list of list of int
        Tiles that share an edge with each tile.
    """

    m: int
    n: int
    centers: NDArray
    polygons: list[NDArray]
    neighbors: list[list[int]]

    @property
    def areas(self) -> NDArray:
        """Area of each tile on the unit sphere."""
        return cell_areas(self.centers, self.polygons)

    @property
    def step(self) -> float:
        """Median angle in radians between the centers of neighboring tiles."""
        angles = [
            math.acos(float(np.clip(self.centers[t] @ self.centers[u], -1.0, 1.0)))
            for t, around in enumerate(self.neighbors)
            for u in around
        ]
        return float(np.median(angles))


def build_grid(m: int, n: int = 0, equalize: bool = True, rotation: float = 0.0) -> SphereGrid:
    """The grid with indices *m* and *n*.

    Parameters
    ----------
    m, n : int
        Indices, ``m >= 1`` and ``n >= 0``; the grid has ``10 * (m * m + m * n + n * n) + 2`` tiles.
    equalize : bool
        Move the tile centers by Lloyd relaxation on the sphere, which makes the tile areas more equal.
    rotation : float
        Rotation of the grid about the polar axis in degrees.
    """
    if m < 1 or n < 0:
        raise ValueError(f"grid indices need m >= 1 and n >= 0, got ({m}, {n})")
    centers = _centers(m, n)
    if equalize:
        centers = _lloyd(centers, _LLOYD_ITERATIONS)
    if rotation:
        t = math.radians(rotation)
        centers = centers @ np.array([[math.cos(t), math.sin(t), 0.0], [-math.sin(t), math.cos(t), 0.0], [0, 0, 1]])
    polygons, neighbors, _ = _cells(centers)
    return SphereGrid(m, n, centers, polygons, neighbors)


def _lloyd(centers: NDArray, iterations: int) -> NDArray:
    """Centers moved to the centers of their cells (Lloyd relaxation on the sphere).

    A cell is the union of the triangles from its center to the Voronoi edges around it. Every Delaunay edge ``(p, q)``
    has one Voronoi edge ``(u, w)``, whose triangles with ``p`` and with ``q`` belong to the two cells.
    """
    for _ in range(iterations):
        triangles = _delaunay(centers)
        a, b, c = (centers[triangles[:, k]] for k in range(3))
        corners = np.cross(b - a, c - a)
        corners /= np.linalg.norm(corners, axis=1, keepdims=True)
        # the two triangles of every Delaunay edge
        edges = np.sort(
            np.column_stack([
                np.r_[triangles[:, 0], triangles[:, 1], triangles[:, 2]],
                np.r_[triangles[:, 1], triangles[:, 2], triangles[:, 0]],
            ]),
            axis=1,
        )
        owner = np.tile(np.arange(len(triangles)), 3)
        _, inverse = np.unique(edges, axis=0, return_inverse=True)
        order = np.argsort(inverse, kind="stable")
        first, second = owner[order[0::2]], owner[order[1::2]]
        pair = edges[order[0::2]]
        u, w = corners[first], corners[second]
        total = np.zeros_like(centers)
        for p in (pair[:, 0], pair[:, 1]):
            c0 = centers[p]
            area = 2.0 * np.arctan2(
                np.abs(np.einsum("ij,ij->i", c0, np.cross(u, w))),
                1.0 + np.einsum("ij,ij->i", c0, u) + np.einsum("ij,ij->i", u, w) + np.einsum("ij,ij->i", w, c0),
            )
            middle = c0 + u + w
            middle /= np.linalg.norm(middle, axis=1, keepdims=True)
            np.add.at(total, p, area[:, None] * middle)
        moved = total / np.linalg.norm(total, axis=1, keepdims=True)
        if np.abs(moved - centers).max() < 1e-7:
            return moved
        centers = moved
    return centers


def area_spread(grid: SphereGrid) -> dict[str, float]:
    """Minimum, maximum and standard deviation of the tile areas relative to their mean."""
    relative = grid.areas / grid.areas.mean()
    return {"min": float(relative.min()), "max": float(relative.max()), "std": float(relative.std())}


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------


def lonlat(vectors: NDArray) -> NDArray:
    """Longitude and latitude in degrees of unit vectors."""
    x, y, z = np.asarray(vectors, dtype=float).T
    return np.column_stack([np.degrees(np.arctan2(y, x)), np.degrees(np.arctan2(z, np.hypot(x, y)))])


def _laea(lon: float, lat: float) -> pyproj.Proj:
    return pyproj.Proj(f"+proj=laea +lat_0={lat} +lon_0={lon} +ellps=WGS84 +units=m +no_defs")


def _outline(polygon: NDArray) -> NDArray:
    """The corners of a tile with points along its edges (great-circle arcs), closed, as unit vectors."""
    out = []
    for a, b in zip(polygon, np.roll(polygon, -1, axis=0), strict=True):
        s = np.linspace(0.0, 1.0, _EDGE_POINTS, endpoint=False)[:, None]
        points = a * (1 - s) + b * s
        out.append(points / np.linalg.norm(points, axis=1, keepdims=True))
    ring = np.vstack(out)
    return np.vstack([ring, ring[:1]])


def local_tile(center: NDArray, polygon: NDArray) -> shapely.Polygon:
    """The tile as a polygon in meters in the equal-area projection centered on its center."""
    lon, lat = lonlat(center[None, :])[0]
    x, y = _laea(lon, lat)(*lonlat(_outline(polygon)).T)
    return shapely.Polygon(np.column_stack([x, y]))


def tile_polygons_lonlat(grid: SphereGrid) -> list[Any]:
    """Every tile as a polygon in longitude and latitude: split at longitude 180, a tile on a pole closed along it."""
    out = []
    for center, polygon in zip(grid.centers, grid.polygons, strict=True):
        lon, lat = lonlat(center[None, :])[0]
        projection = _laea(lon, lat)

        def unproject(xy: NDArray, projection: pyproj.Proj = projection) -> NDArray:
            x, y = np.resize(xy, (max(len(xy), 2), 2)).T
            return np.column_stack(projection(x, y, inverse=True))[: len(xy)]

        out.append(_convert(local_tile(center, polygon), unproject, split=True))
    return out


# ---------------------------------------------------------------------------
# The assignment
# ---------------------------------------------------------------------------


def _regions(data: LayoutData) -> NDArray:
    """Unit vector of the middle of every region."""
    if data.geometry_positions is None:
        raise ValueError("the tile layout on the sphere needs the positions of the regions")
    return data.geometry_positions


def _problem(data: LayoutData, grid: SphereGrid, links: NDArray) -> Any:
    """The assignment problem of ``_single.py`` for the regions of *data* and the tiles of *grid*."""
    from ._single import _island_groups, _pairs_matrix, _Problem

    n = len(_regions(data))
    plane = np.asarray(data.source_gdf.geometry.values, dtype=object)
    forward = pyproj.Transformer.from_crs(_WGS84, plane_crs(), always_xy=True)

    arc = grid.step  # radians
    step = arc * RADIUS  # meters
    centers = np.ascontiguousarray(grid.centers)
    region = np.ascontiguousarray(_regions(data), dtype=float)

    problem = _Problem.__new__(_Problem)
    problem.curved = True
    problem.n = n
    problem.centers, problem.nbrs, problem.step = centers, grid.neighbors, step
    problem.position = region

    # Neighbor pairs and strengths come from the adjacency of the layout data, which includes the seam.
    problem.pairs = [(int(a), int(b)) for a, b in zip(*np.nonzero(np.triu(links, 1)), strict=True)]
    problem.strength = [float(links[a, b]) for a, b in problem.pairs]
    problem.neighbor = _pairs_matrix(n, problem.pairs)

    # Land masses: regions linked by neighbor pairs (across the seam too).
    labels, _ = components_from_adjacency(problem.neighbor.astype(float))
    problem.part = np.asarray(labels, dtype=np.intp)
    # largest land mass first, as in the planar layout
    order = np.argsort(-np.bincount(problem.part), kind="stable")
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    problem.part = rank[problem.part]

    near = problem.neighbor.copy()
    i, j = shapely.STRtree(plane).query(plane, predicate="dwithin", distance=0.5 * step)
    near[i, j] = True
    np.fill_diagonal(near, False)
    from scipy.sparse import csr_array
    from scipy.sparse.csgraph import shortest_path

    problem.hops = shortest_path(csr_array(near), unweighted=True, directed=False)
    problem.islands = _island_groups(list(plane), problem.part, step)
    problem.coast_share = np.zeros(n)  # no coast term on the sphere
    problem.coast_direction = np.zeros((n, 3))

    # Cost of a tile for a region: squared great-circle distance in steps plus the land term. The land under a
    # tile is the share of sample points (center, corners, edge middles) that lie over the land mass.
    cosine = np.clip(region @ centers.T, -1.0, 1.0)
    distance = (np.arccos(cosine) / arc) ** 2
    samples = [
        np.vstack([c, p, (p + np.roll(p, -1, axis=0)) / np.linalg.norm(p + np.roll(p, -1, axis=0), axis=1)[:, None]])
        for c, p in zip(grid.centers, grid.polygons, strict=True)
    ]
    owner = np.concatenate([np.full(len(s), t) for t, s in enumerate(samples)])
    flat = lonlat(np.vstack(samples))
    xs, ys = forward.transform(flat[:, 0], flat[:, 1])
    cover = np.zeros((int(problem.part.max()) + 1, len(centers)))
    for k in range(cover.shape[0]):
        land = shapely.union_all(plane[problem.part == k])
        inside = shapely.contains_xy(land, np.asarray(xs), np.asarray(ys))
        cover[k] = np.bincount(owner, weights=inside, minlength=len(centers)) / np.bincount(
            owner, minlength=len(centers)
        )
    own = cover[problem.part]
    other = cover.sum(axis=0)[None, :] - own
    from ._single import _LAND

    problem.cost = distance + _LAND * (1.0 - 2.0 * own + 2.0 * other)
    problem.land_share = np.minimum(cover.sum(axis=0), 1.0)
    return problem


def assign_to_grid(data: LayoutData, grid: SphereGrid) -> NDArray[np.intp]:
    """Tile of every region of *data*: a linear assignment, then annealing (the planar solver)."""
    from ._links import link_strengths
    from ._single import solve_problem

    links = link_strengths(data.adjacency, len(_regions(data)))
    return solve_problem(_problem(data, grid, links))


def neighbors_kept(tile_of: NDArray[np.intp], links: NDArray, grid: SphereGrid) -> tuple[int, int]:
    """Region pairs that are neighbors in *links* and the number of them whose tiles share an edge."""
    pairs = np.argwhere(np.triu(links, 1) > 0)
    kept = sum(int(tile_of[b] in grid.neighbors[tile_of[a]]) for a, b in pairs)
    return kept, len(pairs)


# ---------------------------------------------------------------------------
# The layout result
# ---------------------------------------------------------------------------


def choose_grid(data: LayoutData, tile_scale: float, resolution: tuple[int, int] | None) -> tuple[int, int]:
    """Indices of the grid: *resolution*, or the smallest grid whose tiles have the area of a region on average.

    A tile has ``tile_scale`` times the mean area of a region (the area of the input divided by its number of
    regions), so the grid needs ``area of the sphere / (tile_scale * mean area)`` tiles, and at least one per region.
    """
    n = len(_regions(data))
    if resolution is not None:
        m, k = resolution
        if tile_count(m, k) < n:
            raise ValueError(f"the grid {resolution} has {tile_count(m, k)} tiles for {n} regions")
        return m, k
    land = float(np.sum(data.source_gdf.geometry.area))
    wanted = max(n, math.ceil(n * 4.0 * math.pi * RADIUS**2 / (tile_scale * land)))
    if wanted > _MAX_TILES:
        raise ValueError(
            f"the data needs a grid of {wanted} tiles (at most {_MAX_TILES}); use a larger tile_scale or give "
            "a resolution"
        )
    return grid_indices(wanted)


def unsupported_options(options: Any, tile_count: bool, group_by: bool) -> list[str]:
    """Names of the options and arguments of the tile layout that have no method on the sphere."""
    given = [
        ("tile_count", tile_count),
        ("group_by", group_by),
        ("compactness", options.compactness is not None),
        ("components", options.components != "separate"),
        ("pre_morph", options.pre_morph),
        ("offset", tuple(options.offset) != (0.0, 0.0)),
        ("tiling", options.tiling != "hexagon"),
    ]
    return [name for name, used in given if used]


def compute_sphere(options: Any, data: LayoutData, show_progress: bool = True) -> TileLayoutResult:
    """The result of the tile layout on the sphere: one tile per region on an icosahedral hexagon grid."""
    from ...symbols import HexagonSymbol, _CenteredTileSymbol
    from .. import _sphere
    from ..layout_result import TileLayoutResult
    from . import TileMetrics

    unsupported = unsupported_options(
        options,
        tile_count=data.counts_G is not None and bool(np.any(data.counts_G != 1)),
        group_by=data.group_ids_G is not None,
    )
    if unsupported:
        raise ValueError(f"the tile layout on the sphere does not support {', '.join(unsupported)}")
    n = len(_regions(data))
    m, k = choose_grid(data, options.tile_scale, options.resolution)
    grid = build_grid(m, k, equalize=True, rotation=options.rotation)
    if show_progress:
        print(f"[tiles] sphere grid ({m}, {k}): {len(grid.centers)} tiles for {n} regions")
    tile_of = assign_to_grid(data, grid)

    # Symbols: every tile is its own shape, in the projection centered on it; a symbol of value size s fills the
    # share (s / reference) of the tile in radius, the reference being the radius of a tile of mean area.
    shapes = [_CenteredTileSymbol(local_tile(grid.centers[t], grid.polygons[t]), (0.0, 0.0)) for t in tile_of]
    radius = np.array([s.radius for s in shapes])
    base_size = float(radius.mean())
    reference = math.sqrt(4.0 * math.pi * RADIUS**2 / len(grid.centers) / math.pi)
    sizes = np.asarray(data.sizes, dtype=float)
    spread = (
        (sizes / reference / (1.0 + options.spacing)) if sizes.max() > 0 else np.full(n, 1.0 / (1.0 + options.spacing))
    )
    positions, data, _ = _sphere.to_result_coordinates(grid.centers[tile_of], data, None)
    transforms = [
        Transform(position=(float(x), float(y)), scale=float(spread[i] * radius[i] / base_size))
        for i, (x, y) in enumerate(positions)
    ]

    tiles = tile_polygons_lonlat(grid)
    import geopandas as gpd

    owner = np.full(len(tiles), -1, dtype=np.intp)
    owner[tile_of] = np.arange(n)
    tile_df = gpd.GeoDataFrame({"geometry_id": owner}, geometry=tiles, crs=_WGS84)
    regions = gpd.GeoDataFrame(
        {"tile_count": np.ones(n, dtype=int), "target_count": np.ones(n, dtype=int)},
        geometry=[tiles[t] for t in tile_of],
        index=data.source_gdf.index,
        crs=_WGS84,
    )
    links = np.maximum(data.adjacency, data.adjacency.T)
    kept, pairs = neighbors_kept(tile_of, links, grid)
    metrics = AlgorithmMetrics(
        converged=True,
        iterations=1,
        final_overlaps=0,
        algorithm=TileMetrics(
            tiling=f"sphere_hexagon({m},{k})",
            tile_size=grid.step * RADIUS,
            n_tiles=len(grid.centers),
            n_allowed=len(grid.centers),
            n_parts=len(set(components_from_adjacency(links)[0])),
            regions_correct=n,
            regions_total=n,
        ),
    )
    metrics.neighbors_kept = (kept, pairs)  # type: ignore[attr-defined]
    return TileLayoutResult(
        canonical_symbol=HexagonSymbol(),
        transforms=transforms,
        base_size=base_size,
        positions=_regions(data),
        sizes=data.sizes,
        adjacency=data.adjacency,
        bounds=data.bounds,
        crs=data.source_gdf.crs.to_wkt() if data.source_gdf.crs is not None else None,
        metrics=metrics,
        tiling_result=None,
        assignments=np.asarray(tile_of, dtype=np.intp),
        tiles_gdf=tile_df,
        regions_gdf=regions,
        counts=np.ones(n, dtype=np.intp),
        allowed_tile_indices=np.arange(len(grid.centers), dtype=np.intp),
        tile_symbols=list(shapes),
        valid_mask=data.valid_mask,
        source_indices=np.arange(n, dtype=np.intp),
        projection="sphere",
    )
