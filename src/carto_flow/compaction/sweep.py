"""
Whether a boundary that is replaced passes over another outline.

A boundary can get to the other side of a whole feature, such as a small island off a coast, without crossing any of
its edges: a chord across the mouth of a bay passes over an island in the bay. A crossing test does not see this, so
every place that replaces a stretch of boundary also asks whether an outline that is not connected to it has changed
sides. The solver needs no such test: it moves vertices in steps too small to pass a vertex or an edge.

The outlines are given by their points. A point has changed sides if the winding number around it has changed, which
for a stretch and its replacement is the winding number of the loop made of both.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import pairwise

import numpy as np
import shapely
from numpy.typing import NDArray
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

# A point closer to a loop than this share of its extent lies on it, and has no side.
_ON = 1e-9


def components(chains: Sequence[NDArray], n: int) -> NDArray:
    """A label for each of ``n`` vertices: vertices that the chains (of vertex numbers) connect have the same one."""
    a = np.concatenate([np.asarray(chain)[:-1] for chain in chains])
    b = np.concatenate([np.asarray(chain)[1:] for chain in chains])
    graph = coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n))
    return connected_components(graph, directed=False)[1]


def winding(points: NDArray, loop: NDArray) -> NDArray:
    """Winding number of the closed loop around each point; 0 for a point on the loop."""
    a, b = loop, np.roll(loop, -1, axis=0)
    d = b - a
    p = points[:, None, :] - a[None, :, :]
    side = d[:, 0] * p[..., 1] - d[:, 1] * p[..., 0]  # positive left of the edge
    up = (p[..., 1] >= 0) & (points[:, None, 1] < b[:, 1]) & (side > 0)
    down = (p[..., 1] < 0) & (points[:, None, 1] >= b[:, 1]) & (side < 0)
    number = up.sum(axis=1) - down.sum(axis=1)
    length = np.maximum((d**2).sum(axis=1), 1e-300)
    t = np.clip((p * d).sum(axis=2) / length, 0.0, 1.0)
    distance = np.linalg.norm(p - t[..., None] * d, axis=2).min(axis=1)
    number[distance <= _ON * np.ptp(loop, axis=0).max()] = 0
    return number


class Outlines:
    """Points of outlines, each with the label of the outline it belongs to.

    Parameters
    ----------
    points : ndarray, shape (n, 2)
    labels : ndarray of int
        One per point; points of connected outlines share their label.
    used : ndarray of int
        The mesh vertex numbers of the first points, sorted; the points after them (obstacles) have none.
    """

    def __init__(self, points: NDArray, labels: NDArray, used: NDArray):
        self.points, self.labels = points, labels
        self.used = used
        self.tree = shapely.STRtree(shapely.points(points))
        self.several = len(np.unique(labels)) > 1

    def around(self, loop: NDArray, own: Sequence[int] | NDArray) -> NDArray:
        """The points in the bounding box of the loop whose outline is not one of ``own``."""
        found = self.tree.query(shapely.box(*loop.min(axis=0), *loop.max(axis=0)))
        return self.points[found[~np.isin(self.labels[found], own)]]

    def refine(self, P: NDArray, s: NDArray, t: NDArray, own: int) -> NDArray:
        """Positions along the polyline ``P`` at which to divide it so that no chord passes over another outline.

        ``s`` holds the length along ``P`` at its vertices, ``t`` the positions of the inner division points asked for,
        and ``own`` the label of the polyline. A chord that passes over a point is split at the vertex of its stretch
        that lies farthest from it, until it passes over none or is a piece of one segment of ``P``.
        """
        if not len(self.around(P, [own])):
            return t
        stops = [0.0, *t.tolist(), float(s[-1])]
        out: list = []
        pending = list(pairwise(stops))[::-1]
        while pending:
            a, b = pending.pop()
            first, last = np.searchsorted(s, a, side="right"), np.searchsorted(s, b, side="left")
            if first < last:  # vertices of P between the two
                ends = np.column_stack([np.interp((a, b), s, P[:, 0]), np.interp((a, b), s, P[:, 1])])
                loop = np.vstack([ends[:1], P[first:last], ends[1:]])
                points = self.around(loop, [own])
                if len(points) and winding(points, loop).any():
                    chord = ends[1] - ends[0]
                    rel = P[first:last] - ends[0]
                    u = np.clip(rel @ chord / max(chord @ chord, 1e-300), 0.0, 1.0)
                    far = first + int(np.argmax(np.linalg.norm(rel - u[:, None] * chord, axis=1)))
                    pending += [(float(s[far]), b), (a, float(s[far]))]
                    continue
            out.append(b)
        return np.asarray(out[:-1])
