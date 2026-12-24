"""
Fixed land that a compaction must not cross.

On the sphere each landmass is compacted in its own view, so its mesh does not contain the coasts of the others. These
coasts are given to the engine as obstacles: polygons in the plane of the view that do not move. The crossing barrier of
the solver treats their vertices and edges like those of the mesh, a topology change and the resampling of an arc are
refused where they would cross them, and an island is not placed on them.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import shapely
from numpy.typing import NDArray

from . import _kernels as K


class Obstacles:
    """The outlines of fixed polygons.

    Parameters
    ----------
    polygons : sequence of shapely.Polygon
        The fixed land. Polygons that share borders are merged, so that only their outline remains.
    longest : float
        Edges longer than this are divided.

    Attributes
    ----------
    polygons : list of shapely.Polygon
        The merged polygons.
    ends : ndarray, shape (2 * n_segments, 2)
        The two ends of every outline segment, one after the other.
    """

    def __init__(self, polygons: Sequence[Any], longest: float):
        merged = shapely.get_parts(shapely.union_all(np.asarray(list(polygons), dtype=object)))
        self.polygons = [p for p in merged if p.geom_type == "Polygon" and p.area > 0]
        segments = []
        for polygon in self.polygons:
            for ring in [polygon.exterior, *polygon.interiors]:
                c = shapely.get_coordinates(shapely.segmentize(ring, longest))
                segments.append(np.stack([c[:-1], c[1:]], axis=1))
        stacked = np.concatenate(segments) if segments else np.empty((0, 2, 2))
        self.ends: NDArray = stacked.reshape(-1, 2)
        self._tree = shapely.STRtree(shapely.linestrings(stacked)) if len(stacked) else None

    def hits(self, a: NDArray, b: NDArray) -> NDArray:
        """Indices of the edges ``a[i]`` to ``b[i]`` that cross or touch an outline."""
        if self._tree is None or not len(a):
            return np.zeros(0, dtype=np.int64)
        edges = shapely.linestrings(np.stack([a, b], axis=1))
        return np.unique(self._tree.query(edges, predicate="intersects")[0])

    def near_pairs(self, X: NDArray, ua: NDArray, ub: NDArray, radius: float) -> tuple:
        """(vertex, segment start, segment end) of all pairs of a mesh and an outline closer than radius.

        Both kinds are included: a mesh vertex with an outline segment, and an outline vertex with the mesh edge
        ``(ua[k], ub[k])``. The fourth value returned holds the outline vertices that occur in a pair; they are
        numbered from ``len(X)``.
        """
        n = len(X)
        none = np.zeros(0, dtype=np.int64)
        if self._tree is None:
            return none, none, none, np.empty((0, 2))
        edges = shapely.linestrings(np.stack([X[ua], X[ub]], axis=1))
        k, j = self._tree.query(edges, predicate="dwithin", distance=radius)
        if not len(k):
            return none, none, none, np.empty((0, 2))
        s0, s1 = n + 2 * j, n + 2 * j + 1
        p = np.concatenate([ua[k], ub[k], s0, s1]).astype(np.int64)
        a = np.concatenate([s0, s0, ua[k], ua[k]]).astype(np.int64)
        b = np.concatenate([s1, s1, ub[k], ub[k]]).astype(np.int64)
        segment = len(ua) + j
        edge = np.concatenate([segment, segment, k, k]).astype(np.int64)
        _, first = np.unique(p * (len(ua) + len(self.ends) // 2) + edge, return_index=True)
        p, a, b = p[first], a[first], b[first]
        keep = K.pair_dist(np.vstack([X, self.ends]), p, a, b) < radius
        p, a, b = p[keep], a[keep], b[keep]
        # keep only the outline vertices that occur in a pair
        used = np.unique(np.concatenate([p, a, b]))
        used = used[used >= n]
        number = np.arange(n + len(self.ends))
        number[used] = n + np.arange(len(used))
        return number[p], number[a], number[b], self.ends[used - n]
