"""Gabriel graph of a set of points.

Functions
---------
gabriel_pairs
    Edges of the Gabriel graph: the Delaunay edges whose diametral disk holds no other point.

Examples
--------
>>> import numpy as np
>>> from carto_flow.geo_utils.gabriel import gabriel_pairs
>>> sorted(gabriel_pairs(np.array([[0.0, 0.0], [4.0, 0.0], [2.0, 0.5], [2.0, 3.0]])))
[(0, 2), (1, 2), (2, 3)]
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import Delaunay, QhullError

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
