"""The lattice that the tile solver works on.

The solver (``_single.py``, ``_anneal.py``) sees a lattice as tile centers in 3D,
one unit normal per tile, the neighbors of each tile, and the squared distance
from points to the tile centers. It has no other knowledge of the surface the
tiles lie on. A planar lattice is the case of centers with ``z = 0`` and the
normal ``(0, 0, 1)`` everywhere; a lattice on another surface supplies its own
centers, normals and distance.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


def lift(xy: NDArray[np.floating]) -> NDArray[np.float64]:
    """Points of a plane, shape ``(k, 2)``, as 3D points with ``z = 0``, shape ``(k, 3)``."""
    xy = np.asarray(xy, dtype=np.float64)
    return np.column_stack([xy, np.zeros(len(xy))])


@dataclass(frozen=True)
class Lattice:
    """Tile centers, normals and neighbors of ``m`` tiles.

    Attributes
    ----------
    centers : NDArray[np.float64]
        Tile centers, shape ``(m, 3)``.
    normals : NDArray[np.float64]
        Unit normal of the surface at each tile, shape ``(m, 3)``. The direction
        between two tiles or two positions is judged in the plane
        perpendicular to the normals there.
    nbrs : list of list of int
        Neighbors of each tile.
    ahead : NDArray[np.int64]
        Shape ``(m, a)``. Column ``k`` holds the tile one step from each tile
        along the k-th direction that the whole lattice shares (4 on squares
        counting both ways, 6 on hexagons), or -1 at the edge. A lattice with
        no shared direction has one column of -1.
    """

    centers: NDArray[np.float64]
    normals: NDArray[np.float64]
    nbrs: list[list[int]]
    ahead: NDArray[np.int64]

    @classmethod
    def planar(cls, centers: NDArray[np.floating], nbrs: list[list[int]]) -> Lattice:
        """Lattice of tiles in a plane, from centers of shape ``(m, 2)``."""
        lifted = lift(centers)
        normals = np.zeros_like(lifted)
        normals[:, 2] = 1.0
        return cls(lifted, normals, nbrs, _straight(lifted, nbrs))

    def __len__(self) -> int:
        return len(self.centers)

    def tangent(self, vectors: NDArray[np.floating], tile: int) -> NDArray[np.float64]:
        """The 3D *vectors*, shape ``(k, 3)``, as directions at *tile*, of the same lengths.

        A direction given at one place is carried to the tile by its projection onto the plane perpendicular to the
        normal there. In a plane every direction lies in it, and the vectors are returned as they are.
        """
        return np.asarray(vectors, dtype=np.float64)

    def squared_distance(self, points: NDArray[np.floating]) -> NDArray[np.float64]:
        """Squared distance from each of ``k`` points, shape ``(k, 3)``, to each tile center, shape ``(k, m)``."""
        return ((points[:, None, :] - self.centers[None, :, :]) ** 2).sum(axis=2)

    def edge_distance(self, allowed: NDArray[np.intp], step: float) -> NDArray[np.float64]:
        """Distance, in steps, of each allowed tile from the edge of the set of allowed tiles.

        On a plane the edge is the boundary of the convex hull of the allowed tile centers. Larger values lie deeper
        inside the set; the tiles at its edge are 0 or close to it.
        """
        from ._assignment import hull_cost

        return np.asarray(hull_cost(self.centers[allowed][:, :2], step), dtype=np.float64)


def _straight(centers: NDArray[np.floating], nbrs: list[list[int]]) -> NDArray[np.int64]:
    """Tile one step along each direction that occurs between neighbors of a planar lattice, or -1.

    Row ``t``, column ``k`` holds the tile next to ``t`` in the k-th direction
    of the lattice, or -1 at the edge of the lattice. A move that pushes a
    region along a straight line uses this table to find the next tile in line.
    """
    directions: list[float] = []  # distinct angles found, in radians
    found: list[tuple[int, int, int]] = []
    for t, around in enumerate(nbrs):
        for u in around:
            offset = centers[u] - centers[t]
            angle = math.atan2(offset[1], offset[0])
            # Same direction as a known one if the angles differ by less than about 2.5 degrees.
            k = next((i for i, other in enumerate(directions) if math.cos(angle - other) > 0.999), len(directions))
            if k == len(directions):
                directions.append(angle)
            found.append((t, k, u))
    out = np.full((len(nbrs), len(directions)), -1, dtype=np.int64)
    for t, k, u in found:
        out[t, k] = u
    return out
