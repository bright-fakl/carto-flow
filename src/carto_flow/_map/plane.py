"""Geometry of the plane. An edge is a straight line between two points ``(x, y)``."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from ..geo_utils.crossings import SegmentGrid

__all__ = ["crossing_edges", "following", "interpolate", "length", "locate", "middle", "ring_areas", "step"]


def following(offsets: NDArray) -> NDArray:
    """For every vertex of rings with these offsets, the position of the next one in its ring."""
    out = np.arange(1, offsets[-1] + 1)
    full = offsets[1:] > offsets[:-1]
    out[offsets[1:][full] - 1] = offsets[:-1][full]
    return out


def length(a: NDArray, b: NDArray) -> NDArray:
    """Length of the edges from *a* to *b*."""
    return np.linalg.norm(b - a, axis=1)


def interpolate(a: NDArray, b: NDArray, t: NDArray) -> NDArray:
    """The points at the fraction *t* of the edges from *a* to *b*."""
    return a + np.asarray(t)[:, None] * (b - a)


def locate(a: NDArray, b: NDArray, q: NDArray) -> tuple[NDArray, NDArray]:
    """For every point *q* the distance to the line of the edge from *a* to *b*, and whether it is between the ends."""
    d = b - a
    q = q - a
    squared = np.maximum(np.einsum("ij,ij->i", d, d), 1e-300)
    t = np.einsum("ij,ij->i", q, d) / squared
    off = np.abs(d[:, 0] * q[:, 1] - d[:, 1] * q[:, 0]) / np.sqrt(squared)
    return off, (t > 0) & (t < 1)


def middle(a: NDArray, b: NDArray) -> NDArray:
    """The middle of the edges from *a* to *b*."""
    return 0.5 * (a + b)


def step(points: NDArray, displacement: NDArray) -> NDArray:
    """The points moved by *displacement*."""
    return points + displacement


def ring_areas(points: NDArray, vertices: NDArray, offsets: NDArray) -> tuple[NDArray, NDArray]:
    """Signed area of every ring, positive counter-clockwise, and the sum of the magnitudes of its terms.

    Ring ``r`` is ``points[vertices[offsets[r]:offsets[r + 1]]]``, without a repeated end point.
    """
    count = np.diff(offsets)
    ring = np.repeat(np.arange(len(count)), count)
    # about the first vertex of the ring, so that the precision does not depend on where the ring is
    origin = points[vertices[offsets[:-1][ring]]]
    u = points[vertices] - origin
    v = points[vertices[following(offsets)]] - origin
    term = 0.5 * (u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])
    return np.bincount(ring, term, len(count)), np.bincount(ring, np.abs(term), len(count))


def crossing_edges(points: NDArray, a: NDArray, b: NDArray) -> NDArray:
    """Pairs ``(k, 2)`` of the edges ``a[i] -> b[i]`` that cross each other, the lower index first."""
    if not len(a):
        return np.zeros((0, 2), dtype=np.int64)
    ends = np.empty((2 * len(a), 2))
    ends[0::2], ends[1::2] = points[a], points[b]
    return SegmentGrid(ends, starts=np.arange(0, 2 * len(a), 2)).crossing_pairs()
