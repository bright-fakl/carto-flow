"""Gabriel graph of a set of points.

Functions
---------
gabriel_pairs
    Edges of the Gabriel graph: the Delaunay edges whose diametral disk holds no other point.
gabriel_pairs_on_sphere
    The same on the unit sphere, with great-circle arcs and spherical disks.

Examples
--------
>>> import numpy as np
>>> from carto_flow.geo_utils.gabriel import gabriel_pairs
>>> sorted(gabriel_pairs(np.array([[0.0, 0.0], [4.0, 0.0], [2.0, 0.5], [2.0, 3.0]])))
[(0, 2), (1, 2), (2, 3)]
>>> from carto_flow.geo_utils.sphere import _unit_vectors
>>> lon, lat = np.array([0.0, 20, -20, 90, -90, 180]), np.array([0.0, 5, 5, 0, 0, 0])
>>> sorted(gabriel_pairs_on_sphere(_unit_vectors(lon, lat)))
[(0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 5)]
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import ConvexHull, Delaunay, QhullError

_CHUNK = 2048  # edges tested at a time, which bounds the memory of the distance table


def gabriel_pairs(pts: NDArray) -> set[tuple[int, int]]:
    """Edges of the Gabriel graph of *pts*, shape (n, 2), as pairs ``(i, j)`` with ``i < j``.

    The Gabriel graph is the subset of the Delaunay edges where no other point lies strictly inside the disk that has
    the edge as its diameter; a point on the circle does not remove the edge. With fewer than three points, or points
    on one line, each point is joined to the next along the line.
    """
    pts = np.asarray(pts, dtype=float)
    try:
        if len(pts) < 3:
            raise QhullError("too few points")
        tri = Delaunay(pts)
    except QhullError:
        order = np.lexsort((pts[:, 1], pts[:, 0]))
        return {(min(a, b), max(a, b)) for a, b in zip(order[:-1].tolist(), order[1:].tolist(), strict=True)}
    edge_set: set[tuple[int, int]] = set()
    for simplex in tri.simplices:
        a, b, c = simplex
        for p, q in [(a, b), (a, c), (b, c)]:
            edge_set.add((min(p, q), max(p, q)))

    edges = np.array(list(edge_set), dtype=np.intp)  # (E, 2)
    n = len(pts)
    idx = np.arange(n)
    keep = np.empty(len(edges), dtype=bool)
    for start in range(0, len(edges), _CHUNK):
        ei, ej = edges[start : start + _CHUNK, 0], edges[start : start + _CHUNK, 1]
        mids = (pts[ei] + pts[ej]) / 2  # (E, 2)
        diff_ij = pts[ei] - pts[ej]
        r2s = (diff_ij * diff_ij).sum(axis=1) / 4  # (E,)

        diff = pts[np.newaxis, :, :] - mids[:, np.newaxis, :]  # (E, n, 2)
        sq_dists = (diff * diff).sum(axis=2)  # (E, n)
        exclude = (idx[np.newaxis, :] == ei[:, np.newaxis]) | (idx[np.newaxis, :] == ej[:, np.newaxis])  # (E, n)
        violates = (sq_dists < r2s[:, np.newaxis]) & ~exclude
        keep[start : start + _CHUNK] = ~violates.any(axis=1)

    return {(int(i), int(j)) for i, j in edges[keep]}


#: A point on the circle of an edge, up to this much in the cosine of the angle, does not remove the edge.
_SPHERE_TOLERANCE = 1e-12


def gabriel_pairs_on_sphere(vectors: NDArray) -> set[tuple[int, int]]:
    """Edges of the Gabriel graph of points on the unit sphere, shape (n, 3), as pairs ``(i, j)`` with ``i < j``.

    The distance is the angle between two points. The candidates are the edges of the spherical Delaunay triangulation,
    which is the convex hull of the points; an edge stays when no other point lies strictly inside the spherical disk
    that has the great-circle arc between its ends as a diameter. The pairs of the graph are the neighbors of the
    spherical Voronoi cells that this test keeps. Antipodal pairs have no such disk and are not edges. With fewer than
    four points, or points that lie on a plane (a great circle, or a circle of latitude), the hull has no volume and
    every pair is tested.
    """
    v = np.asarray(vectors, dtype=float)
    n = len(v)
    try:
        if n < 4:
            raise QhullError("too few points")
        simplices = ConvexHull(v).simplices
        pairs = np.vstack([simplices[:, [0, 1]], simplices[:, [0, 2]], simplices[:, [1, 2]]])
        edges = np.unique(np.sort(pairs, axis=1), axis=0)
    except QhullError:
        edges = np.array([(i, j) for i in range(n) for j in range(i + 1, n)], dtype=np.intp).reshape(-1, 2)

    keep = np.zeros(len(edges), dtype=bool)
    idx = np.arange(n)
    for start in range(0, len(edges), _CHUNK):
        ei, ej = edges[start : start + _CHUNK, 0], edges[start : start + _CHUNK, 1]
        mids = v[ei] + v[ej]
        length = np.linalg.norm(mids, axis=1)  # twice the cosine of half the angle between the ends
        valid = length > 1e-9
        mids /= np.where(valid, length, 1.0)[:, None]
        inside = v @ mids.T > (length / 2.0 + _SPHERE_TOLERANCE)[None, :]  # (n, E)
        inside &= (idx[:, None] != ei[None, :]) & (idx[:, None] != ej[None, :])
        keep[start : start + _CHUNK] = valid & ~inside.any(axis=0)
    return {(int(i), int(j)) for i, j in edges[keep]}
