"""The grids of tiles on the sphere: hexagons on an icosahedron and squares on a cube, with nearly equal areas.

The hexagon grid is the dual of a geodesic subdivision of the icosahedron (a Goldberg polyhedron). For the indices
``(m, n)`` it has ``10 * (m * m + m * n + n * n) + 2`` tiles: 12 pentagons, at the corners of the icosahedron, and
hexagons. A tile is the region of the sphere closer to its center than to any other center (a spherical Voronoi cell),
so the tiles cover the sphere without gaps and overlaps, and their edges are great-circle arcs. Lloyd relaxation moves
every center to the center of its cell, which makes the tile areas nearly equal. Two corners of the icosahedron lie at
the poles, so a pentagon is centered on each pole.

The square grid is a cube sphere (:mod:`._cube_grid`) with ``6 * m * m`` tiles, ``m`` along each edge of the cube; its
index ``n`` is 0. The poles are in the middle of two faces of the cube.

Turning a grid about the polar axis keeps what is at the poles in place.

A grid is a :class:`Lattice` for the tile solver: tile centers are unit vectors, the normal of the sphere at a tile
is its center, and distances are great-circle angles.
"""

from __future__ import annotations

import dataclasses
import functools
import math
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import ConvexHull, cKDTree

from ._cube_grid import cube_cells
from ._lattice import Lattice

_LLOYD_ITERATIONS = 100  # at most; the relaxation stops when no center moves by more than _LLOYD_TOLERANCE
_LLOYD_TOLERANCE = 1e-7

#: Tile shapes that have a grid on the sphere.
TILINGS = ("hexagon", "square")


def tile_count(m: int, n: int = 0, tiling: str = "hexagon") -> int:
    """Tiles of the grid with indices *m* and *n* of the shape *tiling*."""
    if tiling == "square":
        return 6 * m * m
    return 10 * (m * m + m * n + n * n) + 2


def max_minimum(limit: int, tiling: str = "hexagon") -> int:
    """Largest *minimum* of :func:`grid_indices` whose grid is within *limit* tiles.

    The counts of the hexagon grids lie close together, and *limit* itself is returned: the grid can exceed it by a
    few tiles.
    """
    return tile_count(math.isqrt(limit // 6), tiling=tiling) if tiling == "square" else limit


def grid_indices(minimum: int, tiling: str = "hexagon") -> tuple[int, int]:
    """Indices ``(m, n)`` of the grid with the fewest tiles, at least *minimum*.

    For squares ``n`` is 0. For hexagons ``m >= n >= 0``, and of the grids with the same number of tiles, the one with ``n = 0`` or ``n = m`` (the mirror-symmetric ones) is
    taken, then the one with the smaller ``n``.
    """
    if tiling == "square":
        return math.isqrt((max(minimum, 1) - 1) // 6) + 1, 0
    limit = int(math.sqrt(max(minimum, 12) / 10.0)) + 2
    options = [
        (tile_count(m, n), 0 if n in (0, m) else 1, n, m)
        for m in range(1, limit + 1)
        for n in range(m + 1)
        if tile_count(m, n) >= minimum
    ]
    _, _, n, m = min(options)
    return m, n


class SphereLattice(Lattice):
    """A lattice on the unit sphere: centers are unit vectors, normals equal the centers, distances are angles."""

    def tangent(self, vectors: NDArray[np.floating], tile: int) -> NDArray[np.float64]:
        """The 3D *vectors*, shape ``(k, 3)``, as directions at *tile*, of the same lengths.

        Each vector is projected onto the tangent plane at the tile and scaled to its original length; a vector
        along the normal has no direction there and becomes 0.
        """
        vectors = np.asarray(vectors, dtype=np.float64)
        normal = self.normals[tile]
        flat = vectors - (vectors @ normal)[:, None] * normal
        length = np.linalg.norm(flat, axis=1)
        return flat * (np.linalg.norm(vectors, axis=1) / np.where(length > 1e-12, length, 1.0))[:, None]

    def squared_distance(self, points: NDArray[np.floating]) -> NDArray[np.float64]:
        """Squared great-circle angle from each of ``k`` unit vectors, shape ``(k, 3)``, to each tile center."""
        return np.arccos(np.clip(points @ self.centers.T, -1.0, 1.0)) ** 2

    def edge_distance(self, allowed: NDArray[np.intp], step: float) -> NDArray[np.float64]:
        """Great-circle distance, in steps, of each allowed tile from the nearest tile that is not allowed, less one.

        The tiles at the edge of the allowed set are 0. Where every tile is allowed there is no edge, and all are 0.
        """
        outside = np.ones(len(self), dtype=bool)
        outside[allowed] = False
        if not outside.any():
            return np.zeros(len(allowed))
        chord, _ = cKDTree(self.centers[outside]).query(self.centers[allowed])
        angle = 2.0 * np.arcsin(np.clip(chord / 2.0, 0.0, 1.0))
        return np.maximum(angle / step - 1.0, 0.0)


@dataclass(frozen=True)
class SphereGrid:
    """A grid of tiles on the unit sphere.

    Attributes
    ----------
    m, n : int
        Indices of the grid.
    centers : NDArray[np.float64]
        Unit vectors of the tile centers, shape ``(count, 3)``.
    corners : list of NDArray[np.float64]
        Corners of each tile as unit vectors, counter-clockwise seen from outside, shape ``(k, 3)`` with ``k`` 5 or 6
        for hexagons and 4 for squares.
    neighbors : list of list of int
        Tiles that share an edge with each tile.
    corner_neighbors : list of list of int
        Tiles that share only a corner with each tile; none on the hexagon grid, and then the list may be empty.
    """

    m: int
    n: int
    centers: NDArray[np.float64]
    corners: list[NDArray[np.float64]]
    neighbors: list[list[int]]
    corner_neighbors: list[list[int]] = field(default_factory=list)

    def lattice(self) -> SphereLattice:
        """The grid for the tile solver."""
        none = np.full((len(self.centers), 1), -1, dtype=np.int64)  # no direction is shared by all tiles
        return SphereLattice(self.centers, self.centers, self.neighbors, none)

    @property
    def areas(self) -> NDArray[np.float64]:
        """Area of each tile on the unit sphere."""
        return np.array([_fan_areas(c, p).sum() for c, p in zip(self.centers, self.corners, strict=True)])

    @property
    def step(self) -> float:
        """Median angle in radians between the centers of neighboring tiles."""
        angles = [
            math.acos(float(np.clip(self.centers[t] @ self.centers[u], -1.0, 1.0)))
            for t, around in enumerate(self.neighbors)
            for u in around
        ]
        return float(np.median(angles))


def build_grid(m: int, n: int = 0, rotation: float = 0.0, tiling: str = "hexagon") -> SphereGrid:
    """The grid with indices *m* and *n* of the shape *tiling*, turned by *rotation* degrees about the polar axis.

    The grid of the indices is kept for the next call with the same ones.
    """
    if tiling not in TILINGS:
        raise ValueError(f"the sphere has grids of {' and '.join(TILINGS)} tiles, not of {tiling!r}")
    if m < 1 or n < 0 or (tiling == "square" and n != 0):
        raise ValueError(f"grid indices need m >= 1 and n >= 0, and n = 0 for squares, got ({m}, {n})")
    grid = _relaxed(int(m), int(n), tiling)
    if float(rotation) == 0.0:
        return grid
    t = math.radians(float(rotation))
    turn = np.array([[math.cos(t), -math.sin(t), 0.0], [math.sin(t), math.cos(t), 0.0], [0.0, 0.0, 1.0]])
    return dataclasses.replace(grid, centers=grid.centers @ turn.T, corners=[c @ turn.T for c in grid.corners])


@functools.lru_cache(maxsize=4)
def _relaxed(m: int, n: int, tiling: str) -> SphereGrid:
    if tiling == "square":
        centers, corners, neighbors, corner_neighbors = cube_cells(m)
    else:
        centers = _lloyd(_centers(m, n))
        corners, neighbors, _ = _cells(centers)
        corner_neighbors = []
    centers.flags.writeable = False
    for c in corners:
        c.flags.writeable = False
    return SphereGrid(m, n, centers, corners, neighbors, corner_neighbors)


def _icosahedron() -> tuple[NDArray[np.float64], NDArray[np.intp]]:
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
    return vertices, _outward_faces(vertices, ConvexHull(vertices).simplices)


def _outward_faces(points: NDArray[np.float64], simplices: NDArray[np.intp]) -> NDArray[np.intp]:
    """The triangles of a convex hull around the origin, each counter-clockwise seen from outside."""
    a, b, c = (points[simplices[:, k]] for k in range(3))
    flip = np.einsum("ij,ij->i", np.cross(b - a, c - a), a + b + c) < 0
    faces = simplices.copy()
    faces[flip] = faces[flip][:, [0, 2, 1]]
    return faces


def _centers(m: int, n: int) -> NDArray[np.float64]:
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


def _delaunay(centers: NDArray[np.float64]) -> NDArray[np.intp]:
    """Counter-clockwise (seen from outside) triangles of the Delaunay triangulation of points on the sphere."""
    return _outward_faces(centers, ConvexHull(centers).simplices)


def _circumcenters(centers: NDArray[np.float64], triangles: NDArray[np.intp]) -> NDArray[np.float64]:
    """Unit vector of the circumcenter of each triangle of points on the sphere."""
    a, b, c = (centers[triangles[:, k]] for k in range(3))
    corners = np.cross(b - a, c - a)
    return corners / np.linalg.norm(corners, axis=1, keepdims=True)


def _cells(centers: NDArray[np.float64]) -> tuple[list[NDArray[np.float64]], list[list[int]], NDArray[np.float64]]:
    """Corners (unit vectors, counter-clockwise) and neighbors of the Voronoi cell of every point, and its corners.

    The corners of a cell are the circumcenters of the triangles that meet at its point.
    """
    triangles = _delaunay(centers)
    corners = _circumcenters(centers, triangles)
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


def _fan_areas(center: NDArray[np.float64], polygon: NDArray[np.float64]) -> NDArray[np.float64]:
    """Areas on the unit sphere of the triangles from *center* to each edge of *polygon*."""
    b, c = polygon, np.roll(polygon, -1, axis=0)
    a = np.broadcast_to(center, b.shape)
    numerator = np.abs(np.einsum("ij,ij->i", a, np.cross(b, c)))
    denominator = 1.0 + np.einsum("ij,ij->i", a, b) + np.einsum("ij,ij->i", b, c) + np.einsum("ij,ij->i", c, a)
    return 2.0 * np.arctan2(numerator, denominator)


def _lloyd(centers: NDArray[np.float64]) -> NDArray[np.float64]:
    """Centers moved to the centers of their cells, repeated (Lloyd relaxation on the sphere).

    A cell is the union of the triangles from its center to the Voronoi edges around it. Every Delaunay edge ``(p, q)``
    has one Voronoi edge ``(u, w)``, whose triangles with ``p`` and with ``q`` belong to the two cells.
    """
    for _ in range(_LLOYD_ITERATIONS):
        triangles = _delaunay(centers)
        corners = _circumcenters(centers, triangles)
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
        order = np.argsort(inverse.ravel(), kind="stable")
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
        done = np.abs(moved - centers).max() < _LLOYD_TOLERANCE
        centers = moved
        if done:
            break
    return centers
