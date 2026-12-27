"""The square grid on the sphere: a cube sphere whose tiles have nearly equal areas.

Each of the six faces of a cube is cut into ``k`` by ``k`` four-sided tiles and blown up onto the sphere, which gives
``6 * k * k`` tiles with edges along great circles. Four tiles meet at every corner, except at the 8 corners of the
cube, where three do. The poles are in the middle of two faces.

The corners of the tiles are moved on their face so that the tile areas are nearly equal and the two sides of a tile
and its two diagonals are about equally long. A face has the symmetry of a square, and all faces are equal.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import least_squares
from scipy.sparse import csr_array

# Weight of the differences between the sides, and between the diagonals, of a tile against its difference in area.
_SHAPE_WEIGHT = 0.12

# The faces as (normal, u, v) with u x v = normal. The last two are centered on the poles.
_FACES = np.array(
    [
        ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
        ((0, 1, 0), (-1, 0, 0), (0, 0, 1)),
        ((-1, 0, 0), (0, -1, 0), (0, 0, 1)),
        ((0, -1, 0), (1, 0, 0), (0, 0, 1)),
        ((0, 0, 1), (0, 1, 0), (-1, 0, 0)),
        ((0, 0, -1), (0, 1, 0), (1, 0, 0)),
    ],
    dtype=np.int64,
)


def _unit(vectors: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.asarray(vectors / np.linalg.norm(vectors, axis=-1, keepdims=True), dtype=np.float64)


def _triangle_areas(a: NDArray[np.float64], b: NDArray[np.float64], c: NDArray[np.float64]) -> NDArray[np.float64]:
    """Areas of the spherical triangles with the corners *a*, *b* and *c* (unit vectors, counter-clockwise)."""
    numerator = np.einsum("...i,...i", a, np.cross(b, c))
    dot = np.einsum("...i,...i", a, b) + np.einsum("...i,...i", b, c) + np.einsum("...i,...i", c, a)
    return np.asarray(2.0 * np.arctan2(numerator, 1.0 + dot), dtype=np.float64)


def _face_vertices(k: int) -> NDArray[np.float64]:
    """The corners of the tiles of one face, shape ``(k + 1, k + 1, 3)``, as unit vectors in ``(normal, u, v)``.

    The corner ``(i, j)`` is the point ``(1, tan x[i, j], tan x[j, i])`` on the sphere, for angles ``x`` that start
    evenly spaced and are fitted by least squares. ``x[i, j]`` is antisymmetric in ``i`` and symmetric in ``j``
    about the middle of the face, so only one quarter of it is free; the sides of the face stay on the cube edges.
    """
    base = (2.0 * np.arange(k + 1) / k - 1.0) * math.pi / 4.0
    i, j = (a.ravel() for a in np.meshgrid(np.arange(1, (k + 1) // 2), np.arange(k // 2 + 1), indexing="ij"))

    def vertices(free: NDArray[np.float64]) -> NDArray[np.float64]:
        x = np.repeat(base[:, None], k + 1, axis=1)
        x[i, j] = x[i, k - j] = free
        x[k - i, j] = x[k - i, k - j] = -free
        return _unit(np.stack([np.ones_like(x), np.tan(x), np.tan(x.T)], axis=-1))

    if not len(i):  # one or two tiles along an edge: the corners are fixed by the symmetry
        return vertices(np.empty(0))
    area = 4.0 * math.pi / (6 * k * k)

    def residuals(free: NDArray[np.float64]) -> NDArray[np.float64]:
        points = vertices(free)
        a, b, c, d = points[:-1, :-1], points[1:, :-1], points[1:, 1:], points[:-1, 1:]
        areas = _triangle_areas(a, b, c) + _triangle_areas(a, c, d)
        sides = [np.linalg.norm(q - p, axis=-1) for p, q in ((a, b), (b, c), (c, d), (d, a))]
        diagonals = np.linalg.norm(c - a, axis=-1), np.linalg.norm(d - b, axis=-1)
        unequal = [sides[0] - sides[1], sides[2] - sides[3], diagonals[0] - diagonals[1]]
        weight = _SHAPE_WEIGHT / math.sqrt(area)
        return np.concatenate([(areas / area - 1.0).ravel(), *(weight * u.ravel() for u in unequal)])

    # the non-zero entries of the Jacobian: a free angle enters the terms of the tiles that have a corner it moves
    number = np.full((k + 1, k + 1), -1)  # the free angle behind x[i, j], or -1 where the symmetry fixes it
    for rows, columns in ((i, j), (i, k - j), (k - i, j), (k - i, k - j)):
        number[rows, columns] = np.arange(len(i))
    # a corner (i, j) moves with the angles x[i, j] and x[j, i]
    moved = np.stack([number, number.T], axis=-1)
    of_tile = np.concatenate([moved[:-1, :-1], moved[1:, :-1], moved[1:, 1:], moved[:-1, 1:]], axis=-1).reshape(
        k * k, -1
    )
    tile, entry = np.nonzero(of_tile >= 0)
    term = np.concatenate([tile + block * k * k for block in range(4)])  # the four terms of every tile
    angle = np.tile(of_tile[tile, entry], 4)
    sparsity = csr_array((np.ones(len(term)), (term, angle)), shape=(4 * k * k, len(i)))

    return vertices(least_squares(residuals, base[i], jac_sparsity=sparsity).x)


def cube_cells(
    k: int,
) -> tuple[NDArray[np.float64], list[NDArray[np.float64]], list[list[int]], list[list[int]]]:
    """The tiles of the cube sphere with *k* tiles along an edge of the cube.

    Returns
    -------
    centers : NDArray[np.float64]
        Unit vectors of the tile centers, shape ``(6 * k * k, 3)``.
    corners : list of NDArray[np.float64]
        The four corners of each tile as unit vectors, counter-clockwise seen from outside.
    neighbors : list of list of int
        Tiles that share an edge with each tile.
    corner_neighbors : list of list of int
        Tiles that share only a corner with each tile.
    """
    local = _face_vertices(k)
    steps = 2 * np.arange(k + 1) - k
    points, keys = [], []
    for normal, u, v in _FACES:
        points.append(local @ np.stack([normal, u, v]).astype(np.float64))
        # the corner as a point of the lattice on the surface of the cube: equal for the faces that share it
        keys.append(k * normal + steps[:, None, None] * u + steps[None, :, None] * v)

    ids: dict[tuple[int, ...], int] = {}
    vertex: list[NDArray[np.float64]] = []
    tiles: list[list[int]] = []
    for face_points, face_keys in zip(points, keys, strict=True):
        index = np.empty((k + 1, k + 1), dtype=np.int64)
        for a in range(k + 1):
            for b in range(k + 1):
                key = tuple(face_keys[a, b].tolist())
                if key not in ids:
                    ids[key] = len(vertex)
                    vertex.append(face_points[a, b])
                index[a, b] = ids[key]
        tiles += [
            [int(index[a, b]), int(index[a + 1, b]), int(index[a + 1, b + 1]), int(index[a, b + 1])]
            for b in range(k)
            for a in range(k)
        ]
    vertices = np.array(vertex)
    corners = [vertices[tile] for tile in tiles]
    centers = _unit(np.array([c.sum(axis=0) for c in corners]))

    at: list[list[int]] = [[] for _ in range(len(vertices))]
    for t, tile in enumerate(tiles):
        for p in tile:
            at[p].append(t)
    neighbors, corner_neighbors = [], []
    for t, tile in enumerate(tiles):
        shared: dict[int, int] = {}  # corners shared with each other tile
        for p in tile:
            for other in at[p]:
                if other != t:
                    shared[other] = shared.get(other, 0) + 1
        neighbors.append(sorted(o for o, count in shared.items() if count == 2))
        corner_neighbors.append(sorted(o for o, count in shared.items() if count == 1))
    return centers, corners, neighbors, corner_neighbors
